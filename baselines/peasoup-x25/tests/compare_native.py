"""Avoid ODR conflicts with the actual production object in the same process."""
from pathlib import Path
import sys
r=Path(__file__).resolve().parents[1]
v=sys.argv[1]
cap=int(sys.argv[2]) if len(sys.argv)>2 else 16000000
if not (5000000<=cap<=32000000):raise ValueError('unsupported scratch size')
p=r/f'tests/ref{v}.cu'
audit=p.read_text()
s=(r/f'obj/ref{v}.instrument.cuh').read_text()
assert audit.count('bool search25(')==1 and s.count('QMAX = 5000000;')==1
audit=audit.replace('bool search25(', 'bool audited_result(')
audit=audit.replace('#include "ref'+v+'.instrument.cuh"',s.replace('QMAX = 5000000;',f'QMAX = {cap};'))
# This name change also renames the register stubs for the shadow kernels.
audit=audit.replace('fft25::','shadow25::').replace('namespace fft25','namespace shadow25')
audit=audit.replace('bank_search25(','shadow_bank_search25(')
assert 'namespace fft25' not in audit and 'fft25::' not in audit
(r/f'obj/full{v}.cu').write_text(audit)
