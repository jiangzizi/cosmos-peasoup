#include <atomic>
#include <thread>
#include <condition_variable>
#include <mutex>
#include <memory>
#include <future>
#include <cstring>
#include <data_types/timeseries.hpp>
#include <data_types/fourierseries.hpp>
#include <data_types/header.hpp>
#include <data_types/candidates.hpp>
#include <data_types/filterbank.hpp>
#include <transforms/dedisperser.hpp>
#include <transforms/resampler.hpp>
#include <transforms/folder.hpp>
#include <transforms/ffter.hpp>
#include <transforms/dereddener.hpp>
#include <transforms/spectrumformer.hpp>
#include <transforms/birdiezapper.hpp>
#include <transforms/peakfinder.hpp>
#include <transforms/distiller.hpp>
#include <transforms/harmonicfolder.hpp>
#include <transforms/scorer.hpp>
#include <transforms/template_bank_reader.hpp>
#include <utils/exceptions.hpp>
#include <utils/utils.hpp>
#include <utils/stats.hpp>
#include <utils/stopwatch.hpp>
#include <utils/cmdline.hpp>
#include <utils/output_stats.hpp>
#include <utils/progress_monitor.hpp>
#include <string>
#include <iostream>
#include <fstream>
#include <stdio.h>
#include <unistd.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include "cuda.h"
#include "cufft.h"
#include "pthread.h"
#include <cmath>
#include <filesystem>
#include <map>
#include <optional>
#include <thrust/host_vector.h>
#include <thrust/sequence.h>
#include <thrust/extrema.h>


typedef float DedispOutputType;

class MappedSamples {
  void* mapping = MAP_FAILED;
  size_t length = 0;
  size_t offset = 0;

public:
  MappedSamples() = default;
  MappedSamples(const MappedSamples&) = delete;
  MappedSamples& operator=(const MappedSamples&) = delete;
  ~MappedSamples() {
    if (mapping != MAP_FAILED)
      munmap(mapping, length);
  }

  void open_segment(const std::string& path, size_t start, size_t bytes) {
    int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0)
      return;
    struct stat info;
    const auto page_size = sysconf(_SC_PAGESIZE);
    if (page_size > 0 && fstat(fd, &info) == 0 && S_ISREG(info.st_mode)
        && start <= static_cast<size_t>(info.st_size)
        && bytes <= static_cast<size_t>(info.st_size) - start) {
      offset = start % page_size;
      length = offset + bytes;
      mapping = mmap(nullptr, length, PROT_READ, MAP_PRIVATE, fd, start - offset);
    }
    close(fd);
  }

  const char* data() const {
    return mapping == MAP_FAILED ? nullptr : static_cast<const char*>(mapping) + offset;
  }
};

// One segment at a time. Worker joins before the backing buffers are reused.
struct DeviceRows {
  unsigned char* input = nullptr;
  float* rows = nullptr;
  size_t stride = 0;
  std::vector<float> dms;
  ~DeviceRows() { if (rows) cudaFree(rows); if (input) cudaFree(input); }
  static void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
  }
};

// A bounded queue of input segments. The GPU consumes frames in order.
// Each producer uses two pinned slots, alternating read and async DMA.
class Staging {
  static constexpr size_t depth=3;
  size_t lanes=3,chunk=4u<<20,capacity=0,base=0,consumed=0;
  unsigned char *pinned=nullptr,*device=nullptr;
  int fd=-1;
  std::mutex lock;
  std::condition_variable cv;
  bool stop=false;
  std::exception_ptr error;
  std::vector<std::thread> workers;
  std::vector<size_t> ready;
  std::unique_ptr<std::atomic<size_t>[]> cursor;
  std::vector<cudaStream_t> streams;
  std::vector<cudaEvent_t> events;
  void produce(size_t i) {
    try {
      DeviceRows::check(cudaSetDevice(0));
      for(size_t j=0;j<starts.size();++j) {
        {
          std::unique_lock<std::mutex> g(lock);
          cv.wait(g,[&]{return stop || j<consumed+depth;});
          if(stop) return;
        }
        size_t turn=0;
        while(true) {
          size_t a=cursor[j].fetch_add(chunk,std::memory_order_relaxed);
          if(a>=capacity) break;
          size_t k=i*2+(turn++%2),n=std::min(chunk,capacity-a);
          auto slot=pinned+k*chunk;
          DeviceRows::check(cudaEventSynchronize(events[k]));
          for(size_t got=0;got<n;) {
            auto r=pread(fd,slot+got,n-got,base+128ULL*starts[j]+a+got);
            if(r<0 && errno==EINTR) continue;
            if(r<=0) throw std::runtime_error("Short filterbank read");
            got+=r;
          }
          DeviceRows::check(cudaMemcpyAsync(device+(j%depth)*capacity+a,slot,n,cudaMemcpyHostToDevice,streams[i]));
          DeviceRows::check(cudaEventRecord(events[k],streams[i]));
        }
        DeviceRows::check(cudaEventSynchronize(events[2*i]));
        DeviceRows::check(cudaEventSynchronize(events[2*i+1]));
        std::lock_guard<std::mutex> g(lock);
        ++ready[j];cv.notify_all();
      }
    } catch(...) {
      std::lock_guard<std::mutex> g(lock);error=std::current_exception();stop=true;cv.notify_all();
    }
  }
public:
  std::vector<long> starts;
  std::future<void> writer;
  DeviceRows buffers;
  std::shared_ptr<SigprocFilterbank> plan_owner;
  std::shared_ptr<Dedisperser> plan;
  std::vector<float> plan_dms;
  ~Staging() {
    {std::lock_guard<std::mutex> g(lock);stop=true;cv.notify_all();}
    for(auto& worker:workers) worker.join();
    if(writer.valid()) writer.wait();
    for(auto stream:streams) if(stream) {cudaStreamSynchronize(stream);cudaStreamDestroy(stream);}
    for(auto e:events) if(e) cudaEventDestroy(e);
    if(device) cudaFree(device);
    if(pinned) cudaFreeHost(pinned);
    if(fd>=0) close(fd);
  }
  void release() {
    std::lock_guard<std::mutex> g(lock);++consumed;cv.notify_all();
  }
  unsigned char* upload(const std::string& path,size_t begin,size_t bytes) {
    if(!pinned) {
      if(auto v=std::getenv("PS_LANES")) lanes=std::clamp(atoi(v),1,12);
      if(auto v=std::getenv("PS_MB")) chunk=size_t(std::clamp(atoi(v),1,8))<<20;
      fd=open(path.c_str(),O_RDONLY|O_CLOEXEC);
      if(fd<0) throw std::runtime_error("Cannot open observation");
      base=begin-128ULL*starts.at(0);
      capacity=bytes;
      ready.resize(starts.size()); cursor.reset(new std::atomic<size_t>[starts.size()]{});
      for(size_t j=0;j<starts.size();++j) cursor[j].store(0); streams.resize(lanes);events.resize(lanes*2);
      DeviceRows::check(cudaMallocHost(&pinned,lanes*2*chunk));
      DeviceRows::check(cudaMalloc(&device,depth*bytes));
      for(auto& stream:streams) DeviceRows::check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
      for(auto& e:events) DeviceRows::check(cudaEventCreateWithFlags(&e,cudaEventBlockingSync|cudaEventDisableTiming));
      for(size_t i=0;i<lanes;++i) workers.emplace_back([this,i]{produce(i);});
    }
    std::unique_lock<std::mutex> g(lock);
    if(bytes!=capacity || begin!=base+128ULL*starts.at(consumed)) throw std::runtime_error("Invalid segment layout");
    cv.wait(g,[&]{return stop || ready[consumed]==lanes;});
    if(error) std::rethrow_exception(error);
    return device+(consumed%depth)*bytes;
  }
};

class DMDispenser {
private:
  pthread_mutex_t mutex;
  int dm_idx;
  int count;
  ProgressMonitor* prog;

public:
  DMDispenser(int count, ProgressMonitor* pm = nullptr)
    :dm_idx(0), count(count), prog(pm){
    pthread_mutex_init(&mutex, NULL);
  }

  int get_dm_trial_idx(void){
    pthread_mutex_lock(&mutex);
    int retval;
    if (dm_idx >= count){
      retval =  -1;
    } else {
      retval = dm_idx;
      dm_idx++;
      if (prog) prog->tick_dm();
    }
    pthread_mutex_unlock(&mutex);
    return retval;
  }

  virtual ~DMDispenser(){
    pthread_mutex_destroy(&mutex);
  }
};

// A batch has fixed CLI settings and one device. Keep plans, scratch
// arrays and the captured peak-finder graph alive until the batch ends.
struct SearchWorkspace {
  unsigned fft_size;
  float width;
  CuFFTerR2C r2cfft;
  CuFFTerC2R c2rfft;
  DeviceFourierSeries<cufftComplex> d_fseries;
  ReusableDeviceTimeSeries<float, DedispOutputType> d_tim;
  DeviceTimeSeries<float> d_tim_resampled;
  DevicePowerSpectrum<float> d_pspec;
  Dereddener rednoise;
  PeakFinder cand_finder;
  HarmonicSums<float> sums;
  HarmonicFolder harm_folder;
  HarmonicDistiller harm_finder;
  SearchWorkspace(unsigned size, float bin_width, CmdLineOptions& args)
    : fft_size(size), width(bin_width),
      r2cfft(size),
      c2rfft(size),
      d_fseries(size/2+1,bin_width),
      d_tim(size),
      d_tim_resampled(size),
      d_pspec(d_fseries),
      rednoise(size/2+1),
      cand_finder(args.min_snr,args.min_freq,args.max_freq,size),
      sums(d_pspec,args.nharmonics),
      harm_folder(sums, args.single_precision_harmonic_sums),
      harm_finder(args.freq_tol,args.max_harm,false) {}
};

class Worker {
private:
  DispersionTrials<DedispOutputType>& trials;
  const char* direct_samples;
  const DeviceRows* gpu;
  DMDispenser& manager;
  CmdLineOptions& args;
  AccelerationPlan& acc_plan;
  ProgressMonitor* prog; // nullptr → no progress bar
  unsigned int size;
  int device;
  std::map<std::string,Stopwatch> timers;
  std::optional<Keplerian_TemplateBank_Reader>& keplerian_tb;
  bool elliptical_orbit_search;

  void preprocess_time_series(DedispersedTimeSeries<DedispOutputType>& tim,
    ReusableDeviceTimeSeries<float, DedispOutputType>& d_tim) {
        if (args.verbose) {
            std::cout << "Copying time series to device (DM=" << tim.get_dm() << ")\n";
            std::cout << "Transferring " << tim.get_nsamps() << " samples\n";
        }
        d_tim.copy_from_host(tim);
        if (args.verbose) std::cout << "Copy from host complete\n";
        if (args.verbose) std::cout << "Removing baseline\n";
        d_tim.remove_baseline(std::min(tim.get_nsamps(), d_tim.get_nsamps()));
        if (args.verbose) std::cout << "Baseline removed\n";
        if (size > tim.get_nsamps()) {
            if (args.verbose) std::cout << "Padding with zeros\n";
            d_tim.fill(tim.get_nsamps(), d_tim.get_nsamps(), 0);
        }
        if (args.verbose) std::cout << "Preprocessing done\n";
    }
  // 2) FFT -> rednoise + zap + stats

  void remove_rednoise_and_zap(ReusableDeviceTimeSeries<float, DedispOutputType>& d_tim,
    CuFFTerR2C& r2cfft,
    CuFFTerC2R& c2rfft,
    DeviceFourierSeries<cufftComplex>& d_fseries,
    DevicePowerSpectrum<float>& d_pspec,
    Dereddener& rednoise,
    Zapper* bzap,
    SpectrumFormer& former,
    float& mean, float& rms, float& std) {

    if (args.verbose) std::cout << "Executing forward FFT\n";
    r2cfft.execute(d_tim.get_data(), d_fseries.get_data());
    if (args.verbose) std::cout << "Forming power spectrum\n";
    former.form(d_fseries, d_pspec);
    if (args.verbose) std::cout << "Calculating running median\n";
    rednoise.whiten(d_pspec,d_fseries);
    if (bzap) {
        if (args.verbose) std::cout << "Zapping birdies\n";
        bzap->zap(d_fseries);
    }
    if (args.verbose) std::cout << "Forming interpolated spectrum\n";
    former.form_interpolated(d_fseries, d_pspec);
    if (args.verbose) std::cout << "Computing stats\n";
    //stats::stats<float>(d_pspec.get_data(), d_pspec.get_nbins(), &mean, nullptr, &std);
    //Check later if d_pspec.get_nbins() = size/2+1 (should be true)
    stats::stats<float>(d_pspec.get_data(), size/2+1, &mean, &rms, &std);
    if (args.verbose) std::cout << "Inverse FFT\n";
    c2rfft.execute(d_fseries.get_data(), d_tim.get_data());
    if (args.verbose) std::cout << "Rednoise removal and zapping complete\n";

    }

  
void run_search_and_find_candidates(float* resampled,
    CuFFTerR2C& r2cfft,
    CuFFTerC2R& c2rfft,
    DeviceFourierSeries<cufftComplex>& d_fseries,
    DevicePowerSpectrum<float>& d_pspec,
    SpectrumFormer& former,
    HarmonicSums<float>& sums,
    HarmonicFolder& harm_folder,
    PeakFinder& cand_finder,
    HarmonicDistiller& harm_finder,
    SpectrumCandidates& trial_cands,
    CandidateCollection& output_cands,
    float mean, float std, unsigned int size) {

#ifdef PEASOUP_EXPERIMENTAL_N26_FUSION
    if (!r2cfft.execute_fused_power(resampled, d_fseries.get_data(), d_pspec.get_data(),
                                    mean * size, std * size))
#endif
    {
        if (args.verbose) std::cout << "Executing forward FFT\n";
        r2cfft.execute(resampled, d_fseries.get_data());
        if (args.verbose) std::cout << "Forming normalised interpolated power spectrum\n";
        former.form_normalised_interpolated(d_fseries, d_pspec, mean * size, std * size);
    }
    if (args.verbose) std::cout << "Summing harmonics and finding peaks\n";
    if (sums.size() != 4 || (args.single_precision_harmonic_sums && std::getenv("PS_DENSE")) ||
        !cand_finder.find_fused_harmonic_candidates(d_pspec, trial_cands,args.single_precision_harmonic_sums)) {
        harm_folder.fold(d_pspec);
        cand_finder.find_candidates(d_pspec, trial_cands);
        cand_finder.find_candidates(sums, trial_cands);
    }
    if (args.verbose) std::cout << "Distilling harmonics\n";
    output_cands.append(harm_finder.distill(trial_cands.cands));
}

void run_acceleration_time_domain_resampler(
    ReusableDeviceTimeSeries<float, DedispOutputType>& d_tim,
    DeviceTimeSeries<float>& d_tim_resampled,
    float acc, unsigned int size) {
    if (args.verbose) std::cout << "Resampling to " << acc << " m/s/s\n";
    TimeDomainResampler resampler;
    resampler.resampleII(d_tim, d_tim_resampled, size, acc);
    if (args.verbose) std::cout << "Resampling complete\n"; 
}


void run_acceleration_search(int idx,
    AccelerationPlan& acc_plan,
    CandidateCollection& accel_search_cands,
    std::vector<float>& acc_list,
    DedispersedTimeSeries<DedispOutputType>& tim,
    ReusableDeviceTimeSeries<float, DedispOutputType>& d_tim,
    DeviceTimeSeries<float>& d_tim_resampled,
    CuFFTerR2C& r2cfft,
    CuFFTerC2R& c2rfft,
    DeviceFourierSeries<cufftComplex>& d_fseries,
    DevicePowerSpectrum<float>& d_pspec,
    SpectrumFormer& former,
    HarmonicSums<float>& sums,
    HarmonicFolder& harm_folder,
    PeakFinder& cand_finder,
    HarmonicDistiller& harm_finder,
    float mean, float std, unsigned int size
)
{
    if (args.verbose) std::cout << "Generating acceleration list\n";
    acc_plan.generate_accel_list(tim.get_dm(), args.cdm, acc_list);
    if (args.verbose) std::cout << "Searching " << acc_list.size() << " acceleration trials for DM " << tim.get_dm() << "\n";
    
    PUSH_NVTX_RANGE("Acceleration-Loop",1)

    unsigned group_size = acc_list.size() >= 16 ? 16 : 4;
    // Tune N26 on Ada. Retain a four-trial fallback when memory is limited.
    cudaDeviceProp props{};
    int gpu;
    float* group_buffer = nullptr;
    if (size == (1u << 26) && acc_list.size() >= group_size &&
        cudaGetDevice(&gpu) == cudaSuccess &&
        cudaGetDeviceProperties(&props, gpu) == cudaSuccess &&
        props.major == 8 && props.minor == 9) {
        for (;;) {
            const auto bytes = sizeof(float) * size * group_size;
            const auto status = cudaMalloc(&group_buffer, bytes);
            if (status == cudaSuccess)
                break;
            if (status != cudaErrorMemoryAllocation)
                throw std::runtime_error(cudaGetErrorString(status));
            cudaGetLastError();
            group_buffer = nullptr;
            if (group_size == 4)
                break;
            group_size = 4;
        }
    }
    std::unique_ptr<float, decltype(&cudaFree)> group(group_buffer, cudaFree);

    for (size_t first = 0; first < acc_list.size();) {
        const size_t remaining = acc_list.size() - first;
        const unsigned requested = remaining >= group_size ? group_size : 4;
        const bool grouped = group && remaining >= requested &&
            device_resample_group(d_tim.get_data(), group.get(), size,
                                  acc_list.data() + first, d_tim.get_tsamp(), requested);
        const size_t count = grouped ? requested : 1;
        if (!grouped)
            run_acceleration_time_domain_resampler(d_tim, d_tim_resampled, acc_list[first], size);
        for (size_t j = 0; j < count; ++j) {
            SearchParams accel_search;
            accel_search.acc = acc_list[first + j];
            SpectrumCandidates trial_cands(tim.get_dm(), idx, accel_search);
            float* resampled = grouped ? group.get() + j * size : d_tim_resampled.get_data();
            run_search_and_find_candidates(
                resampled, r2cfft, c2rfft, d_fseries, d_pspec, former,
                sums, harm_folder, cand_finder, harm_finder, trial_cands,
                accel_search_cands, mean, std, size);
            if (prog)
                prog->tick_bin();
        }
        first += count;
    }
    POP_NVTX_RANGE
}

void run_circular_orbit_search_resampler(
    ReusableDeviceTimeSeries<float, DedispOutputType>& d_tim,
    DeviceTimeSeries<float>& d_tim_resampled, unsigned int size,
    double n, double a1, double phi,  double tsamp, double inverse_tsamp) {
    if (args.verbose) std::cout << "Resampling to circular orbit with n=" << n << ", a1=" << a1 << ", phi=" << phi << "\n";
    TimeDomainResampler resampler;
    resampler.circular_orbit_resampler(d_tim, d_tim_resampled, size, n, a1, phi, tsamp, inverse_tsamp);
    if (args.verbose) std::cout << "Resampling complete\n"; 
}

void run_elliptical_orbit_search_resampler(
    ReusableDeviceTimeSeries<float, DedispOutputType>& d_tim,
    DeviceTimeSeries<float>& d_tim_resampled, unsigned int size,
    double n, double a1, double phi, double omega, double ecc,
    double tsamp, double inverse_tsamp) {
    if (args.verbose) std::cout << "Resampling to elliptical orbit with n=" << n << ", a1=" << a1 << ", phi=" << phi << ", omega=" << omega << ", ecc=" << ecc << "\n";
    TimeDomainResampler resampler;

    if (ecc >= 0.8) {
        if (args.verbose) std::cout << "Using BT model resampler for high eccentricity orbit\n";
        resampler.bt_model_resampler(d_tim, d_tim_resampled, n, a1, phi, omega, ecc, tsamp, inverse_tsamp, size);
    }
    else {
        if (args.verbose) std::cout << "Using ELL8 resampler for low eccentricity orbit\n";
        resampler.ell8_resampler(d_tim, d_tim_resampled, n, a1, phi, omega, ecc, tsamp, inverse_tsamp, size);
       
    }
}

void exact_resampler_elliptical(
    ReusableDeviceTimeSeries<float, DedispOutputType>& d_tim,
    DeviceTimeSeries<float>& d_tim_resampled, unsigned int size,
    double n, double a1, double phi, double omega, double ecc,
    double tsamp) {

    TimeDomainResampler resampler;
    // Interpolator resampler part.
    double minele, maxele;
    double binary_start_time = phi/n;
    thrust::host_vector<double> t_binary_grid(size);
    //Create a uniform grid every tsamp seconds from binary_start_time
    thrust::sequence(t_binary_grid.begin(), t_binary_grid.end(), binary_start_time, tsamp);
    thrust::device_vector<double> d_t_binary_grid = t_binary_grid;
    // t_telescope_nonuniform is the arrival time of the signal at the telescope after subtracting roemer delay. This is a non-uniform grid.
    thrust::host_vector<double> t_telescope_nonuniform(size);
    thrust::device_vector<double> d_t_telescope_nonuniform = t_telescope_nonuniform;
    /* Thrust vectors cannot be directly passed onto cuda kernels. Hence you need to cast them as raw pointers */
    double* d_t_binary_grid_ptr = thrust::raw_pointer_cast(d_t_binary_grid.data());
    double* d_t_telescope_nonuniform_ptr = thrust::raw_pointer_cast(d_t_telescope_nonuniform.data());
    resampler.subtract_roemer_delay_elliptical_bt_model(d_t_binary_grid_ptr, d_t_telescope_nonuniform_ptr, n, a1, phi, omega, ecc, tsamp, size);

    // Find min. and max. of the telescope arrival time non-uniform grid. We only use the min.
    find_min_max(d_t_telescope_nonuniform, &minele, &maxele);
    if (args.verbose) std::cout << "Roemer delay min: " << minele << ", max: " << maxele << "\n";
    /* Using minimum value of roemer delay, now generate your output samples.
    say minimum is 5400.0, array is then 5400, 5400 + tsamp, 5400 + 2*.tsamp + ... 5400 + (total_samples - 1) * tsamp */ 

    thrust::host_vector<double> t_binary_target(size);
    // Using the minima of d_t_telescope_nonuniform, our goal now is to create a target uniform grid separated every tsamp seconds.
    thrust::sequence(t_binary_target.begin(), t_binary_target.end(), minele, tsamp);
    thrust::device_vector<double> d_t_binary_target = t_binary_target;
    double* d_t_binary_target_ptr = thrust::raw_pointer_cast(d_t_binary_target.data());
    resampler.resample_using_1D_lerp(d_t_telescope_nonuniform_ptr, d_tim, size, d_t_binary_target_ptr, d_tim_resampled);
}

void exact_resampler_circular(
    ReusableDeviceTimeSeries<float, DedispOutputType>& d_tim,
    DeviceTimeSeries<float>& d_tim_resampled, unsigned int size,
    double n, double a1, double phi,
    double tsamp) {

    // Only the roemer delay part is different for circular orbit.

    TimeDomainResampler resampler;
    // Interpolator resampler part.
    double minele, maxele;
    double binary_start_time = phi/n;
    thrust::host_vector<double> t_binary_grid(size);
    //Create a uniform grid every tsamp seconds from binary_start_time
    thrust::sequence(t_binary_grid.begin(), t_binary_grid.end(), binary_start_time, tsamp);
    thrust::device_vector<double> d_t_binary_grid = t_binary_grid;
    // t_telescope_nonuniform is the arrival time of the signal at the telescope after subtracting roemer delay. This is a non-uniform grid.
    thrust::host_vector<double> t_telescope_nonuniform(size);
    thrust::device_vector<double> d_t_telescope_nonuniform = t_telescope_nonuniform;
    /* Thrust vectors cannot be directly passed onto cuda kernels. Hence you need to cast them as raw pointers */
    double* d_t_binary_grid_ptr = thrust::raw_pointer_cast(d_t_binary_grid.data());
    double* d_t_telescope_nonuniform_ptr = thrust::raw_pointer_cast(d_t_telescope_nonuniform.data());
    resampler.subtract_roemer_delay_circular(d_t_binary_grid_ptr, d_t_telescope_nonuniform_ptr, n, a1, phi, tsamp, size);
    // Find min. and max. of the telescope arrival time non-uniform grid. We only use the min.
    find_min_max(d_t_telescope_nonuniform, &minele, &maxele);
    if (args.verbose) std::cout << "Roemer delay min: " << minele << ", max: " << maxele << "\n";
    /* Using minimum value of roemer delay, now generate your output samples.
    say minimum is 5400.0, array is then 5400, 5400 + tsamp, 5400 + 2*.tsamp + ... 5400 + (total_samples - 1) * tsamp */ 

    thrust::host_vector<double> t_binary_target(size);
    // Using the minima of d_t_telescope_nonuniform, our goal now is to create a target uniform grid separated every tsamp seconds.
    thrust::sequence(t_binary_target.begin(), t_binary_target.end(), minele, tsamp);
    thrust::device_vector<double> d_t_binary_target = t_binary_target;
    double* d_t_binary_target_ptr = thrust::raw_pointer_cast(d_t_binary_target.data());
    resampler.resample_using_1D_lerp(d_t_telescope_nonuniform_ptr, d_tim, size, d_t_binary_target_ptr, d_tim_resampled);
}


       
void run_keplerian_search(int idx,
    Keplerian_TemplateBank_Reader& keplerian_tb,
    CandidateCollection& keplerian_search_cands,
    DedispersedTimeSeries<DedispOutputType>& tim,
    ReusableDeviceTimeSeries<float, DedispOutputType>& d_tim,
    DeviceTimeSeries<float>& d_tim_resampled,
    CuFFTerR2C& r2cfft,
    CuFFTerC2R& c2rfft,
    DeviceFourierSeries<cufftComplex>& d_fseries,
    DevicePowerSpectrum<float>& d_pspec,
    SpectrumFormer& former,
    HarmonicSums<float>& sums,
    HarmonicFolder& harm_folder,
    PeakFinder& cand_finder,
    HarmonicDistiller& harm_finder,
    float mean, float std, unsigned int size,
    double tsamp, double inverse_tsamp
    ) {

    const auto& n   = keplerian_tb.get_n();
    const auto& a1  = keplerian_tb.get_a1();
    const auto& phi = keplerian_tb.get_phi();
    const auto& omega  = keplerian_tb.get_omega();
    const auto& ecc  = keplerian_tb.get_ecc();


    if (elliptical_orbit_search) {
        if (args.exact_resampler) {
                if (args.verbose) std::cout << "Using exact BT model LERP resampler for elliptical orbit search\n";
                for (size_t kk = 0; kk < a1.size(); ++kk) {
                    exact_resampler_elliptical(d_tim, d_tim_resampled, size, n[kk], a1[kk], phi[kk], omega[kk], ecc[kk], tsamp);
                    SearchParams elliptical_orbit_search;
                    elliptical_orbit_search.n = n[kk];
                    elliptical_orbit_search.a1 = a1[kk];
                    elliptical_orbit_search.phi = phi[kk];
                    elliptical_orbit_search.omega = omega[kk];
                    elliptical_orbit_search.ecc = ecc[kk];
                    SpectrumCandidates trial_cands(tim.get_dm(), idx, elliptical_orbit_search);
                    run_search_and_find_candidates(
                        d_tim_resampled.get_data(), r2cfft, c2rfft, d_fseries, d_pspec, former,
                        sums, harm_folder, cand_finder, harm_finder, trial_cands,
                        keplerian_search_cands, mean, std, size); 
                    // Update progress bar
                    if (prog) prog->tick_bin();     
            }
        }
        else {
            if (args.verbose) std::cout << "Using nearest neighbour resampler for elliptical orbit search\n";
            for (size_t kk = 0; kk < a1.size(); ++kk) {
                run_elliptical_orbit_search_resampler(d_tim, d_tim_resampled, size, n[kk], a1[kk], phi[kk], omega[kk], ecc[kk], tsamp, inverse_tsamp);
                SearchParams elliptical_orbit_search;
                elliptical_orbit_search.n = n[kk];
                elliptical_orbit_search.a1 = a1[kk];
                elliptical_orbit_search.phi = phi[kk];
                elliptical_orbit_search.omega = omega[kk];
                elliptical_orbit_search.ecc = ecc[kk];
                SpectrumCandidates trial_cands(tim.get_dm(), idx, elliptical_orbit_search);
                run_search_and_find_candidates(
                    d_tim_resampled.get_data(), r2cfft, c2rfft, d_fseries, d_pspec, former,
                    sums, harm_folder, cand_finder, harm_finder, trial_cands,
                    keplerian_search_cands, mean, std, size);
                // Update progress bar
                if (prog) prog->tick_bin(); 
            }
        }

    }
    // Circular orbit search
    else {
        if (args.exact_resampler) {
            for (size_t kk = 0; kk < a1.size(); ++kk) {
                if (args.verbose) std::cout << "Using exact LERP resampler for circular orbit search\n";
                exact_resampler_circular(d_tim, d_tim_resampled, size, n[kk], a1[kk], phi[kk], tsamp);
                SearchParams circular_orbit_search;
                circular_orbit_search.n = n[kk];
                circular_orbit_search.a1 = a1[kk];
                circular_orbit_search.phi = phi[kk];
                SpectrumCandidates trial_cands(tim.get_dm(), idx, circular_orbit_search);
                run_search_and_find_candidates(
                    d_tim_resampled.get_data(), r2cfft, c2rfft, d_fseries, d_pspec, former,
                    sums, harm_folder, cand_finder, harm_finder, trial_cands,
                    keplerian_search_cands, mean, std, size);
                // Update progress bar
                if (prog) prog->tick_bin();
            }
        }
        else {
            if(size==(1u<<25) && sums.size()==4 && args.single_precision_harmonic_sums &&
               !std::getenv("PS25_ORIGINAL") && !a1.empty()) {
              std::vector<Trial25> trials25(a1.size());
              for(size_t k=0;k<a1.size();++k) trials25[k]={n[k],a1[k],phi[k]};
              std::vector<Peak25> records;
              auto ranges=cand_finder.ranges25(d_pspec.get_nbins(),d_pspec.get_bin_width());
              if(search25(d_tim.get_data(),tsamp,mean*size,std*size,trials25,ranges,records)) {
                size_t cursor=0;
                for(size_t kk=0;kk<a1.size();++kk) {
                  SearchParams orbit;
                  orbit.n=n[kk];orbit.a1=a1[kk];orbit.phi=phi[kk];
                  SpectrumCandidates trial(tim.get_dm(),idx,orbit);
                  cand_finder.unpack25(trial,records,cursor,kk,d_pspec.get_nbins(),d_pspec.get_bin_width());
                  keplerian_search_cands.append(harm_finder.distill(trial.cands));
                  if(prog)prog->tick_bin();
                }
                if(cursor!=records.size()) throw std::runtime_error("Inconsistent peak buffer");
                return;
              }
              std::cerr<<"FFT25 unsupported configuration, using the complete fallback."<<std::endl;
            }
            ErrorChecker::defer_barriers()=true;
            unsigned width=8;
            if(auto val=std::getenv("PS_GROUP")) width=std::clamp(atoi(val),0,8);
            float* ptr=nullptr;
            if(size!=(1u<<25) || !width || cudaMalloc(&ptr,size_t(width)*size*sizeof(float))!=cudaSuccess) {
              cudaGetLastError();width=0;
            }
            std::unique_ptr<float,decltype(&cudaFree)> group(ptr,cudaFree);
            for(size_t first=0;first<a1.size();) {
              unsigned count=std::min<size_t>(width,a1.size()-first);
              bool grouped=count && grouped_orbits(d_tim.get_data(),ptr,size,n.data()+first,
                   a1.data()+first,phi.data()+first,tsamp,inverse_tsamp,count);
              if(!grouped) {
                count=1;
                run_circular_orbit_search_resampler(d_tim,d_tim_resampled,size,n[first],a1[first],phi[first],tsamp,inverse_tsamp);
              }
              for(size_t kk=first;kk<first+count;++kk) {
                SearchParams circular_orbit_search;
                circular_orbit_search.n = n[kk];
                circular_orbit_search.a1 = a1[kk];
                circular_orbit_search.phi = phi[kk];
                SpectrumCandidates trial_cands(tim.get_dm(), idx, circular_orbit_search);
                run_search_and_find_candidates(
                    grouped ? ptr+(kk-first)*size : d_tim_resampled.get_data(), r2cfft, c2rfft, d_fseries, d_pspec, former,
                    sums, harm_folder, cand_finder, harm_finder, trial_cands,
                    keplerian_search_cands, mean, std, size);
                // Update progress bar
                if (prog) prog->tick_bin();
            }
              first+=count;
            }
            ErrorChecker::defer_barriers()=false;
            DeviceRows::check(cudaDeviceSynchronize());
        }
    }
}

public:
  CandidateCollection dm_trial_cands;

  inline void find_min_max(thrust::device_vector<double> &dev_vec, double *min, double *max){
    thrust::pair<thrust::device_vector<double>::iterator,thrust::device_vector<double>::iterator> tuple;
    tuple = thrust::minmax_element(dev_vec.begin(),dev_vec.end());
    *min = *(tuple.first);
    *max = *tuple.second;
}

  Worker(DispersionTrials<DedispOutputType>& trials, DMDispenser& manager,
	 AccelerationPlan& acc_plan, CmdLineOptions& args, unsigned int size, int device, ProgressMonitor* prog,
         std::optional<Keplerian_TemplateBank_Reader>& keplerian_tb, bool elliptical_orbit_search,
         const char* direct_samples, const DeviceRows* gpu)
    :trials(trials)
    ,direct_samples(direct_samples),gpu(gpu)
    ,manager(manager)
    ,acc_plan(acc_plan)
    ,args(args)
    ,size(size)
    ,device(device)
    ,prog(prog)
    ,keplerian_tb(keplerian_tb)
    ,elliptical_orbit_search(elliptical_orbit_search)  
  {}

  void start(std::unique_ptr<SearchWorkspace>* reusable=nullptr)
  {
    
    cudaSetDevice(device);
    Stopwatch pass_timer;
    pass_timer.start();

    float tobs = size*trials.get_tsamp();
    float bin_width = 1.0/tobs;
    double tsamp = trials.get_tsamp();
    double inverse_tsamp = 1.0 / tsamp;
    DedispersedTimeSeries<DedispOutputType> tim;
    SpectrumFormer former;
    std::unique_ptr<SearchWorkspace> local;
    auto& owned = reusable ? *reusable : local;
    if (!owned || owned->fft_size!=size || owned->width!=bin_width)
      owned.reset(new SearchWorkspace(size,bin_width,args));
    auto& ws=*owned;
    auto& r2cfft = ws.r2cfft;
    auto& c2rfft = ws.c2rfft;
    auto& d_fseries = ws.d_fseries;
    auto& d_tim = ws.d_tim;
    auto& d_tim_resampled = ws.d_tim_resampled;
    auto& d_pspec = ws.d_pspec;
    auto& rednoise = ws.rednoise;
    auto& cand_finder = ws.cand_finder;
    auto& sums = ws.sums;
    auto& harm_folder = ws.harm_folder;
    auto& harm_finder = ws.harm_finder;
    float mean,std,rms;
    int idx;

    if(args.single_precision_harmonic_sums){
        if (args.verbose) std::cout << "Using single precision harmonic sums\n";
    }else {
        if (args.verbose) std::cout << "Using double precision harmonic sums\n";
    }
    
    

    // Set up zapper if requested
    Zapper* bzap = nullptr; 
    if (!args.zapfilename.empty()) {            
        if (args.verbose) 
          std::cout << "Using zapfile: " << args.zapfilename << "\n";
        bzap = new Zapper(args.zapfilename);     
      }
    
    std::vector<float> acc_list;
    AccelerationDistiller acc_still(tobs,args.freq_tol,true);



	PUSH_NVTX_RANGE("DM-Loop",0)
    while (true) {
        idx = manager.get_dm_trial_idx();
        if (idx == -1) break;
        if (gpu) {
            tim.set_dm(gpu->dms.at(idx));
            tim.set_nsamps(gpu->stride);
            tim.set_tsamp(tsamp);
            d_tim.set_tsamp(tsamp);
            DeviceRows::check(cudaMemcpyAsync(d_tim.get_data(), gpu->rows+idx*gpu->stride,
                                               gpu->stride*sizeof(float), cudaMemcpyDeviceToDevice));
            d_tim.remove_baseline(gpu->stride);
            if (size > gpu->stride) d_tim.fill(gpu->stride, size, 0);
        } else if (direct_samples) {
            tim.set_dm(0.0f);
            tim.set_nsamps(size);
            tim.set_tsamp(tsamp);
            d_tim.set_tsamp(tsamp);
            cudaMemcpy(d_tim.get_data(), direct_samples, sizeof(float) * size, cudaMemcpyHostToDevice);
            ErrorChecker::check_cuda_error("Error copying single-channel data");
            device_decode_single_channel_u32(d_tim.get_data(), size);
            d_tim.remove_baseline(size);
        } else {
            trials.get_idx(idx, tim, size);
            preprocess_time_series(tim, d_tim);
        }
        remove_rednoise_and_zap(d_tim, r2cfft, c2rfft, d_fseries, d_pspec, rednoise, bzap, former, mean, rms, std);

        if (keplerian_tb) {
            
            if (args.verbose) std::cout << "Searching Keplerian templates for DM " << tim.get_dm() << "\n";
            

            CandidateCollection keplerian_search_cands;
           
            run_keplerian_search(
                idx, *keplerian_tb, keplerian_search_cands, tim, d_tim, d_tim_resampled,
                r2cfft, c2rfft, d_fseries, d_pspec, former, sums, harm_folder,
                cand_finder, harm_finder, mean, std, size, tsamp, inverse_tsamp);
            
            if (args.distill_circular_orbit_cands) {
                if (args.verbose) std::cout << "Distilling circular orbit candidates\n";
                Template_Bank_Circular_Distiller circular_distiller(args.freq_tol,true);
                dm_trial_cands.append(circular_distiller.distill(keplerian_search_cands.cands));
            } else {
                if (args.verbose) std::cout << "Not distilling circular orbit candidates\n";
                dm_trial_cands.append(keplerian_search_cands.cands);
            }
        }

        else {
        
            CandidateCollection accel_search_cands;
            
            // Acceleration search only
            run_acceleration_search(
                idx, acc_plan, accel_search_cands, acc_list, tim, d_tim, d_tim_resampled, r2cfft, c2rfft,
                d_fseries, d_pspec, former, sums, harm_folder, cand_finder,
                harm_finder, mean, std, size);

            if (args.verbose) std::cout << "Distilling accelerations" << std::endl;
            dm_trial_cands.append(acc_still.distill(accel_search_cands.cands));
        }
    }
	POP_NVTX_RANGE

    if (args.zapfilename!="")
      delete bzap;

    if (args.verbose)
      std::cout << "DM processing took " << pass_timer.getTime() << " seconds"<< std::endl;
  }

};

void* launch_worker_thread(void* ptr){
  reinterpret_cast<Worker*>(ptr)->start();
  return NULL;
}


bool getFileContent(std::string fileName, std::vector<float> & vecOfDMs)
{
    // Open the File
    std::ifstream in(fileName.c_str());
    // Check if object is valid
    if(!in)
    {
        std::cerr << "Cannot open the File : "<<fileName<<std::endl;
        return false;
    }
    std::string str;
    float fl;
    // Read the next line from File untill it reaches the end.
    while (std::getline(in, str))
    {
        // Line contains string of length > 0 then save it in vector
        if(str.size() > 0)
            fl = std::atof(str.c_str());
            //fl = std::stof(str); //c++11
            vecOfDMs.push_back(fl);
    }
    //Close The File
    in.close();
    return true;
}






static int search_segment(CmdLineOptions args, bool batch, Staging* stage=nullptr, std::unique_ptr<SearchWorkspace>* workspace=nullptr)
{
  std::map<std::string,Stopwatch> timers;
  timers["reading"]      = Stopwatch();
  timers["dedispersion"] = Stopwatch();
  timers["searching"]    = Stopwatch();
  timers["folding"]      = Stopwatch();
  timers["total"]        = Stopwatch();
  timers["total"].start();


  ProgressMonitor* progPtr = nullptr;


  int nthreads = std::min(Utils::gpu_count(),args.max_num_threads);
  nthreads = std::max(1,nthreads);

  /* Could do a check on the GPU memory usage here */

  if (args.verbose)
    std::cout << "Using file: " << args.infilename << std::endl;
  std::string filename(args.infilename);
  std::filesystem::path filpath = filename;

  if(args.timeseries_dump_dir == "" && args.no_search){
    std::cout << "-nosearch is only useful if you are only dumping timeseries. Otherwise it does nothing." << std::endl;
  }

 
  if (args.nsamples > 0 && args.size > 0 && args.nsamples > args.size) ErrorChecker::throw_error("nsamples cannot be > fft size.");
  if (args.size > 0 && args.nsamples == 0){
     args.nsamples =  args.size;
    }  

  timers["reading"].start();
  auto file_owner=std::make_shared<SigprocFilterbank>(filename,args.start_sample,args.nsamples);
  auto& filobj=*file_owner;
  SigprocHeader header = filobj.get_header();
  timers["reading"].stop();

  if (args.progress_bar){
    printf("Filterbank Reading Complete\n");
  }
  unsigned int size;
  if (args.size == 0){
    size =  Utils::prev_power_of_two(filobj.get_effective_nsamps()); // By this time  fft size = effective nsamps in the default case. 
  }
    else {
    size = args.size;
  }
  //Set for pepoch calculation later
  filobj.size = size;


  if (args.verbose)
    std::cout << "Effective nsamples " << filobj.get_effective_nsamps() << " points" << std::endl;


  DMDistiller dm_still(args.freq_tol,true);
  HarmonicDistiller harm_still(args.freq_tol,args.max_harm,true,false);
  CandidateCollection dm_cands;



  AccelerationPlan acc_plan(
    args.acc_start, // m/s^2
    args.acc_end,   // m/s^2
    args.acc_tol,   // dimensionless
    args.acc_pulse_width * 1e-6, // cmd line arg is microseconds but needs to be passed as seconds
    size, // Number of samples in FFT. Set based on segment samples and power of 2.
    filobj.get_tsamp(), // seconds
    filobj.get_cfreq() * 1e6, // from header in MHz needs converted to Hz
    filobj.get_foff() * 1e6 // from header in MHz needs converted to Hz
    );
 

  std::optional<Keplerian_TemplateBank_Reader> keplerian_tb;

  if (args.keplerian_tb_file != "none") {
    if (args.verbose)
        std::cout << "Using template bank file: " << args.keplerian_tb_file << std::endl;

    keplerian_tb.emplace(args.keplerian_tb_file);
    if (args.verbose) std::cout << "Loaded " << keplerian_tb->get_n().size()  << " templates\n";
}

  // Compute the “elliptical or circular” flag once
  bool elliptical_orbit_search = false;
  if (keplerian_tb && keplerian_tb->get_num_columns() == 5) {
    elliptical_orbit_search = true;
  }


  if (args.verbose)
    std::cout << "Generating DM list" << std::endl;
  std::vector<float> full_dm_list;

  if (args.dm_file=="none") {
    Dedisperser dedisperser(filobj, nthreads);
    dedisperser.generate_dm_list(args.dm_start, args.dm_end, args.dm_pulse_width, args.dm_tol);
    full_dm_list = dedisperser.get_dm_list();
  }
  else {
      bool result = getFileContent(args.dm_file, full_dm_list);
  }

  float nbytes = args.host_ram_limit_gb * 1e9;
  std::size_t ndm_trial_gulp = std::size_t(nbytes / (filobj.get_effective_nsamps() * sizeof(float)));
  if (ndm_trial_gulp == 0)
  {
    throw std::runtime_error("Insufficient RAM specified to allow for dedispersion");
  }
  else if (ndm_trial_gulp > full_dm_list.size())
  {
    ndm_trial_gulp = full_dm_list.size();
  }
  for(std::size_t idx=0; idx < full_dm_list.size(); idx += ndm_trial_gulp){
    std::size_t start = idx;
    std::size_t end   = (idx + ndm_trial_gulp) > full_dm_list.size() ? full_dm_list.size(): (idx + ndm_trial_gulp) ;
    if(args.verbose) std::cout << "Gulp start: " << start << " end: " << end << std::endl;
    std::vector<float> dm_list_chunk(full_dm_list.begin() + start,  full_dm_list.begin() + end);
    if (args.verbose){
    std::cout << dm_list_chunk.size() << " DM trials" << std::endl;
    for (std::size_t ii = 0; ii < dm_list_chunk.size(); ii++)
    {
      std::cout << dm_list_chunk[ii] << std::endl;
    }
    std::cout << "Executing dedispersion" << std::endl;
    }

    timers["dedispersion"].start();
    PUSH_NVTX_RANGE("Dedisperse",3)
    DispersionTrials<DedispOutputType> trials(filobj.get_tsamp());
    std::cout <<"dedispersing...." <<std::endl;
    MappedSamples mapped;
    // A single unmasked channel at DM=0 needs only libdedisp's sample
    // conversion, which the search worker can do in its own GPU buffer.
    if (header.nchans == 1 && header.nifs == 1 && header.nbits == 32
        && !header.signed_data && full_dm_list.size() == 1 && full_dm_list[0] == 0.0f
        && args.killfilename.empty() && args.timeseries_dump_dir.empty()
        && size > 0 && size == filobj.get_effective_nsamps()) {
      mapped.open_segment(filename, header.size + filobj.get_start_sample() * sizeof(float),
                          size * sizeof(float));
    }

    std::size_t gulp_size;
    if (args.dedisp_gulp == -1){
      gulp_size = filobj.get_effective_nsamps();
    } else {
      gulp_size = args.dedisp_gulp;
    }
    if(args.verbose){
      std::cout<< "Starting to dedisperse filterbank from Sample:" << filobj.get_start_sample() 
            << " to " << filobj.get_end_sample() << " samples, with gulp size of " << gulp_size << " samples" << std::endl;
    }
    DeviceRows local_rows;
    auto& gpu=stage ? stage->buffers : local_rows;
    bool use_rows=false;
    if (!mapped.data()) {
      const size_t n = filobj.get_effective_nsamps();
      const bool eligible=batch && full_dm_list.size()==dm_list_chunk.size() &&
          nthreads==1 && header.nchans==128 && header.nbits==8 &&
          header.nifs==1 && !header.signed_data && n==size && n<=(1u<<21) &&
          gulp_size>=n && dm_list_chunk.size()<=32 && args.timeseries_dump_dir.empty()
          && !std::getenv("PEASOUP_HOST_DM");
      // Input layout, mask and DM trials are constant within a batch.
      std::shared_ptr<Dedisperser> plan;
      if (eligible && stage && stage->plan && stage->plan_dms==dm_list_chunk)
        plan=stage->plan;
      else {
        plan=std::make_shared<Dedisperser>(filobj,nthreads);
        if(!args.killfilename.empty()) plan->set_killmask(args.killfilename);
        plan->set_dm_list(dm_list_chunk);
        if(eligible && stage) {
          stage->plan=plan;
          stage->plan_owner=file_owner;
          stage->plan_dms=dm_list_chunk;
        }
      }
      auto& dedisperser=*plan;
      MappedSamples raw;
      if (eligible && !stage)
        raw.open_segment(filename,header.size+128ULL*filobj.get_start_sample(),n*128);
      // Preserve the exact per-gulp lengths and overlap of the host path.
      // Read directly from the mapped SIGPROC payload and keep DM rows on the GPU.
      size_t freebytes=0,devicebytes=0;
      if (!batch && nthreads==1 && header.nchans==128 && header.nbits==8 &&
          header.nifs==1 && !header.signed_data && n==size && size==(1u<<25) &&
          n>dedisperser.delay() && gulp_size>=2*dedisperser.delay() &&
          gulp_size>0 && gulp_size<=(1u<<21) && dm_list_chunk.size()<=32 &&
          args.timeseries_dump_dir.empty() && !std::getenv("PEASOUP_HOST_DM") &&
          cudaMemGetInfo(&freebytes,&devicebytes)==cudaSuccess &&
          freebytes>size_t(n)*dm_list_chunk.size()*4+(size_t(8)<<30)) {
        raw.open_segment(filename,header.size+128ULL*filobj.get_start_sample(),n*128);
      }
      if(!batch && raw.data()){
        const size_t delay=dedisperser.delay(),stride=n-delay;
        gpu.stride=stride;gpu.dms=dm_list_chunk;
        DeviceRows::check(cudaMalloc(&gpu.rows,stride*gpu.dms.size()*sizeof(float)));
        DeviceRows::check(cudaMalloc(&gpu.input,128*gulp_size));
        float *temp=nullptr;
        DeviceRows::check(cudaMalloc(&temp,gulp_size*gpu.dms.size()*sizeof(float)));
        std::unique_ptr<float,decltype(&cudaFree)> tmp_owner(temp,cudaFree);
        for(size_t pos=0;pos<stride;){
          size_t len=std::min(n-pos,gulp_size);
          DeviceRows::check(cudaMemcpy(gpu.input,raw.data()+pos*128,len*128,cudaMemcpyHostToDevice));
          dedisperser.execute_device(len,gpu.input,temp);
          size_t width=(len-delay)*sizeof(float);
          DeviceRows::check(cudaMemcpy2D(gpu.rows+pos,stride*sizeof(float),temp,width,
            width,gpu.dms.size(),cudaMemcpyDeviceToDevice));
          pos+=len-delay;
        }
        DeviceRows::check(cudaStreamSynchronize(nullptr));
        use_rows=true;
        if(std::getenv("PS25_VERIFY_DM")){
          dedisperser.dedisperse(trials,filobj.get_start_sample(),filobj.get_end_sample(),gulp_size);
          std::vector<float> one(stride);
          for(size_t row=0;row<gpu.dms.size();row++){
            DeviceRows::check(cudaMemcpy(one.data(),gpu.rows+row*stride,stride*4,cudaMemcpyDeviceToHost));
            if(std::memcmp(one.data(),trials.get_data_ptr()+row*stride,stride*4))
              throw std::runtime_error("Non-identical dedispersion");
          }
          std::cout<<"Verified "<<stride*gpu.dms.size()<<" DM samples byte for byte."<<std::endl;
        }
        std::cout<<"Device-resident DM rows: "<<gpu.dms.size()<<std::endl;
      } else if (eligible && (stage || raw.data()) && n>dedisperser.delay()) {
        use_rows=true;
        if(gpu.rows && (gpu.stride!=n-dedisperser.delay() || gpu.dms.size()!=dm_list_chunk.size())) {
          DeviceRows::check(cudaFree(gpu.rows));gpu.rows=nullptr;
        }
        gpu.stride = n - dedisperser.delay();
        gpu.dms = dm_list_chunk;
        if(!gpu.rows) DeviceRows::check(cudaMalloc(&gpu.rows, gpu.stride*gpu.dms.size()*sizeof(float)));
        unsigned char* input;
        if (stage) {
          input=stage->upload(filename,header.size+128ULL*filobj.get_start_sample(),n*128);
        } else {
          DeviceRows::check(cudaMalloc(&gpu.input, n*128));
          DeviceRows::check(cudaMemcpy(gpu.input, raw.data(), n*128, cudaMemcpyHostToDevice));
          input=gpu.input;
        }
        dedisperser.execute_device(n, input, gpu.rows);
        DeviceRows::check(cudaStreamSynchronize(nullptr));
        std::cout << "device dedispersion" << std::endl;
      } else {
        dedisperser.dedisperse(trials, filobj.get_start_sample(), filobj.get_end_sample(), gulp_size);
      }
    }
    if(use_rows && stage) stage->release();
    POP_NVTX_RANGE
    //trials.set_nsamps(size);
    timers["dedispersion"].stop();
    
    std::cout << "Setting FFT length to " << size << " points" << std::endl;
    std::cout <<"Starting searching..."  << std::endl;

    //Multithreading commands
    timers["searching"].start();
    
    std::vector<Worker*> workers(nthreads);
    std::vector<pthread_t> threads(nthreads);

    std::size_t total_bin_trials;
    if (keplerian_tb) {
        total_bin_trials = full_dm_list.size() * keplerian_tb->get_n().size();
    } else {
        // number of acceleration trials changes with each DM.
        total_bin_trials = 0;
        std::vector<float> acc_tmp;
        for (float dm : full_dm_list) {
            acc_tmp.clear();
            acc_plan.generate_accel_list(dm, args.cdm, acc_tmp);
            total_bin_trials += acc_tmp.size();
        }
    }
   
    // choose your time step for the progress bar
    if (args.progress_bar) {
        double dm_step  = 0.05;
        double bin_step = 0.05;
        auto   t_step   = std::chrono::seconds(3600); // 1 hour
        progPtr = new ProgressMonitor(full_dm_list.size(),
                                    total_bin_trials,
                                    dm_step, bin_step, t_step);
    }

    DMDispenser dispenser(use_rows ? gpu.dms.size() : mapped.data() ? 1 : trials.get_count(), progPtr);
 

    if (args.timeseries_dump_dir != ""){
      std::cout << "Dumping time series to " << args.timeseries_dump_dir << std::endl;
      std::cout << "filename without ext: " << filpath.stem().string() << std::endl;
      std::filesystem::create_directories(args.timeseries_dump_dir);
      for (int ii=0;ii<dm_list_chunk.size();ii++){
        trials.write_timeseries_to_file(args.timeseries_dump_dir, filpath.stem().string(), ii, header);
      }
      if(args.no_search){
        std::cout << "No search requested, exiting" << std::endl;
        return 0;
      }
    }
    
    for (int ii=0;ii<nthreads;ii++){
      workers[ii] = new Worker(trials, dispenser, acc_plan, args, size, ii, progPtr,
                               keplerian_tb, elliptical_orbit_search, mapped.data(), use_rows ? &gpu : nullptr);
      if (use_rows && workspace) {
        ErrorChecker::defer_barriers()=true;
        workers[ii]->start(workspace);
        ErrorChecker::defer_barriers()=false;
        DeviceRows::check(cudaStreamSynchronize(nullptr));
      }
      else pthread_create(&threads[ii], NULL, launch_worker_thread, (void*) workers[ii]);
    }

    if(args.verbose)
      std::cout << "Joining worker threads" << std::endl;

    for (int ii=0; ii<nthreads; ii++){
      if (!use_rows || !workspace) pthread_join(threads[ii],NULL);
      dm_cands.append(workers[ii]->dm_trial_cands.cands);
      delete workers[ii];
    }
    if (progPtr) progPtr->finish(); 
    timers["searching"].stop();

  }

  if (args.verbose)
    std::cout << "Distilling DMs" << std::endl;
  
  CandidateFileWriter cand_files(args.outdir);
  //cand_files.write_binary(dm_cands.cands,"candidates.peasoup");

  auto xml=std::make_shared<OutputFileWriter>();
  auto& stats=*xml;
  stats.add_misc_info();
  stats.add_header(filename);
  if (keplerian_tb) {
    stats.add_search_parameters(args, &*keplerian_tb);
  } else {
    stats.add_search_parameters(args, nullptr);
  }
  stats.add_segment_parameters(filobj, args);
  stats.add_dm_list(full_dm_list);

  std::vector<float> acc_list;
  acc_plan.generate_accel_list(args.cdm, args.cdm, acc_list);
  stats.add_acc_list(acc_list, args.cdm);

  std::vector<int> device_idxs;
  for (int device_idx=0;device_idx<nthreads;device_idx++)
    device_idxs.push_back(device_idx);
  stats.add_gpu_info(device_idxs);
  auto write_result=[xml,file_owner,cands=std::move(dm_cands.cands),
                     mapping=std::move(cand_files.byte_mapping),timers,dir=args.outdir,args,dm_still,harm_still]() mutable {
  cands = dm_still.distill(cands);
  cands = harm_still.distill(cands);

  CandidateScorer cand_scorer(file_owner->get_tsamp(),file_owner->get_cfreq(), file_owner->get_foff(),
			      fabs(file_owner->get_foff())*file_owner->get_nchans());
  cand_scorer.score_all(cands);

  if (args.verbose)
    std::cout << "Setting up time series folder" << std::endl;

  if (args.verbose)
    std::cout << "Writing output files" << std::endl;

  int new_size = std::min(args.limit,(int) cands.size());
  cands.resize(new_size);


    xml->add_candidates(cands,mapping,*file_owner);
    timers["total"].stop();
    xml->add_timing_info(timers);
    xml->to_file(dir+"/overview.xml");
  };
  if(stage && !args.progress_bar) {
    if(stage->writer.valid()) stage->writer.get();
    stage->writer=std::async(std::launch::async,std::move(write_result));
  } else {
    write_result();
    timers["total"].stop();
  }
  if (progPtr) {
        delete progPtr;
        progPtr = nullptr;
    }
  //Print time for dedispersion, searching and total
  if (args.progress_bar) {
        std::cout << "Dedispersion took " << timers["dedispersion"].getTime() << " seconds" << std::endl;
        std::cout << "Searching took " << timers["searching"].getTime() << " seconds" << std::endl;
        std::cout << "Total time taken: " << timers["total"].getTime() << " seconds" << std::endl;
    }
  std::cout << "all done" << std::endl;

  return 0;
}

int main(int argc, char** argv) {
  CmdLineOptions args;
  if (!read_cmdline_options(args,argc,argv)) return 1;
  const char* path = std::getenv("PEASOUP_SEGMENTS");
  if (!path) return search_segment(args,false);
  std::ifstream list(path);
  if (!list) throw std::runtime_error("Cannot open segment list");
  const auto root = std::filesystem::path(args.outdir);
  std::string line;
  std::vector<long> offsets;
  while (std::getline(list,line)) {
    std::istringstream in(line);
    std::string extra;
    if (!(in >> args.start_sample) || args.start_sample < 0 || (in >> extra))
      throw std::runtime_error("Expected one non-negative sample offset per line");
    offsets.push_back(args.start_sample);
  }
  if (offsets.empty() || !list.eof()) return 1;
  Staging stage;
  stage.starts=offsets;
  bool pipeline=!std::getenv("PEASOUP_NO_STAGE") && args.size>0 && (!args.nsamples || args.nsamples==args.size);
  if(pipeline) {
    SigprocFilterbank check(args.infilename,0,args.size);
    for(long start:offsets)
      if(static_cast<size_t>(start)+args.size>check.get_total_nsamps()) pipeline=false;
  }
  std::unique_ptr<SearchWorkspace> workspace;
  for (size_t index=0;index<offsets.size();++index) {
    args.start_sample=offsets[index];
    args.outdir = (root / (std::string(index<10 ? "seg0":"seg")+std::to_string(index))).string();
    std::filesystem::create_directories(args.outdir);
    int rc=search_segment(args,true,pipeline?&stage:nullptr,
                          &workspace);
    if (rc) return rc;
  }
  if(stage.writer.valid()) stage.writer.get();
  return 0;
}
