"""Allow only complete, logged subdivisions after a per-chunk overflow."""
from pathlib import Path
import re
def dense_chunks(text,n,require=20000,capacity=5000000):
    records=[]
    pending=[]
    total=0
    for x in text.splitlines():
        m=re.search(r'Splitting dense bank of (\d+) templates at (\d+)',x)
        if m:
            size,i=map(int,m.groups())
            if size!=(pending.pop() if pending else require) or i!=size//16*8 or i<=0:
                raise ValueError('noncontiguous overflow blocks')
            pending.extend([size-i,i])
        m=re.search(r'^FFT25 trials (\d+) peaks (\d+)',x)
        if m:
            size,num=map(int,m.groups())
            if size!=(pending.pop() if pending else require) or num>capacity:
                raise ValueError('truncated batch')
            total+=num
            if not pending:
                records.append(total)
                total=0
    if len(records)!=n or pending or total:
        raise ValueError(('chunk count',len(records),n,len(pending)))
    return records
def twin_chunks(text,n):
    runs=text.split("NATIVE_START ")[1:]
    if not runs or n%len(runs):raise ValueError('missing native calls')
    result=[]
    for i,r in enumerate(runs):
        production,shadow=r.split('NATIVE_STOP ')
        a=dense_chunks(production,n//len(runs))
        b=dense_chunks(shadow,n//len(runs),capacity=16000000)
        count=sum(a)
        stamp=f'sequence={i} n={len(a)*20000} records={count}'
        if a!=b or not shadow.startswith(stamp+'\n') or f'NATIVE_VERIFIED {stamp} bytes={count*16}\n' not in shadow:
            raise ValueError('native comparison incomplete')
        result+=a
    return result
if __name__=='__main__':
    import sys
    parse=twin_chunks if len(sys.argv)>3 and sys.argv[3]=='twin' else dense_chunks
    print('complete',len(parse(Path(sys.argv[1]).read_text(errors='replace'),int(sys.argv[2]))))
