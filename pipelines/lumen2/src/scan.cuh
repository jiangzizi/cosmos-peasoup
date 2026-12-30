// For finite nonnegative p, the byte is ceil(2*p) up to 31. Any byte
// above 31 forces exact checking of its quartet. A value that clips on
// conversion also forces exact checking. Nonfinite input is conservative.
DEV unsigned char scan_tag(float p) {
  return (unsigned char)__float2uint_ru(fminf(255.f,p+p));
}
// Integer weights have no magnitude-dependent rounding regions. Their
// selectors repeat after 8 octets, respectively 16 quartets for the parent.
constexpr unsigned sel_oct(unsigned g,unsigned K){
  unsigned b=(8*g*K)%64;
  unsigned s=0;
  for(unsigned j=0;j<8;j++)s|=(((b+j*K+8)>>4)&7u)<<(j*4);
  return s;
}
constexpr unsigned sel_extra(unsigned g){
  unsigned t=0;
  for(unsigned K=9;K<16;K++)
    if((8*g*K)%64+7*K+8>=128)t|=1u<<K;
  return t;
}
constexpr unsigned sel_odd(unsigned g,unsigned K){
  unsigned s=0;
  for(unsigned t=0;t<2;t++){
    unsigned k=K+2*t;
    for(unsigned j=0;j<4;j++)
      s|=((((4*g*k)%64+j*k+8)>>4)&7u)<<(j*4+16*t);
  }
  return s;
}
#define LUM_O(g,k) {sel_oct(g,k),sel_oct(g,k+1),sel_oct(g,k+2),sel_oct(g,k+3)}
#define LUM_LAST(g) {sel_oct(g,13),sel_oct(g,14),sel_oct(g,15),sel_extra(g)}
#define LUM_ROW(k) {LUM_O(0,k),LUM_O(1,k),LUM_O(2,k),LUM_O(3,k),LUM_O(4,k),LUM_O(5,k),LUM_O(6,k),LUM_O(7,k)}
#define LUM_ODD(g) {sel_odd(g,1),sel_odd(g,5),sel_odd(g,9),sel_odd(g,13)}
static __device__ uint4 oct_lut[4][8]={
  LUM_ROW(1),LUM_ROW(5),LUM_ROW(9),
  {LUM_LAST(0),LUM_LAST(1),LUM_LAST(2),LUM_LAST(3),LUM_LAST(4),LUM_LAST(5),LUM_LAST(6),LUM_LAST(7)}};
static __device__ uint4 odd_lut[16]={
  LUM_ODD(0),LUM_ODD(1),LUM_ODD(2),LUM_ODD(3),LUM_ODD(4),LUM_ODD(5),LUM_ODD(6),LUM_ODD(7),
  LUM_ODD(8),LUM_ODD(9),LUM_ODD(10),LUM_ODD(11),LUM_ODD(12),LUM_ODD(13),LUM_ODD(14),LUM_ODD(15)};
#undef LUM_ODD
#undef LUM_ROW
#undef LUM_LAST
#undef LUM_O

// Reject only when all bytes are <=31. Then all subtotals through 8
// factors fit in bytes. A and B are the 1/2-factor sums, C/D the 4/8,
// U the odd 8 and E the total. Every exact term is <= tag*0.5f; every
// prefix sum of these upper bounds is exactly representable in FP32, so
// round-to-nearest monotonicity applies at every original addition.
DEV unsigned scan_flags(const unsigned (&z)[16]){
  unsigned high=0;
  #pragma unroll
  for(int k=0;k<16;k++)high|=z[k];
  unsigned A=z[15], B=A+z[7], C=B+z[3]+z[11];
  unsigned D=C+z[1]+z[5]+z[9]+z[13];
  unsigned U=z[0]+z[2]+z[4]+z[6]+z[8]+z[10]+z[12]+z[14];
  unsigned E=D+U;
  // Any byte >=128 in D or U forces checking the group. Otherwise E<256.
  // If E>=128 in any byte that likewise forces checking. In the remaining
  // case all offsets are carry-free. The bit-7 tests detect >26/34/46/68/106.
  unsigned f=(A+0x65656565u)|(B+0x5d5d5d5du)|(C+0x51515151u)|D|U|E|
             (D+0x3b3b3b3bu)|(E+0x15151515u);
  return (high&0xe0e0e0e0u)|(f&0x80808080u);
}
DEV uint3 scan_triple(const unsigned *tags, unsigned g){
  QPLane19 lut;
  #pragma unroll
  for(int i=0;i<4;i++) lut.sel[i]=__ldg(&oct_lut[i][g&7]);
  lut.odd=__ldg(&odd_lut[g&15]);
  unsigned z[16],b[16],p[16];
  #define LS_PAIR(K) {uint2 x=qp_eight19<K,false>(tags,g,lut);z[K-1]=x.x;b[K-1]=x.y;}
  #define LS_BOTH(K) LS_PAIR(K) p[2*K-1]=__byte_perm(z[K-1],b[K-1],0x6420); p[2*K-2]=qp_odd19<2*K-1,false>(tags,g,lut)
  LS_BOTH(1);LS_BOTH(2);LS_BOTH(3);LS_BOTH(4);
  LS_BOTH(5);LS_BOTH(6);LS_BOTH(7);LS_BOTH(8);
  #undef LS_BOTH
  unsigned parent=scan_flags(p);
  LS_PAIR(16);LS_PAIR(12);LS_PAIR(10);LS_PAIR(14);
  LS_PAIR(9);LS_PAIR(11);LS_PAIR(13);LS_PAIR(15);
  #undef LS_PAIR
  return {parent,scan_flags(z),scan_flags(b)};
}
