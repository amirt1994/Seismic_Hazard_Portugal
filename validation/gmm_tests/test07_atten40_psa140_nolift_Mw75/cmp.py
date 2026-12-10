import io, contextlib, numpy as np
from openquake.hazardlib.imt import PGA, SA
from openquake.hazardlib.gsim.taherian_2025_modified_test6_inland import Taherian2025ModifiedTest6Inland as A6i
from openquake.hazardlib.gsim.taherian_2025_modified_test6_offshore import Taherian2025ModifiedTest6Offshore as A6o
from openquake.hazardlib.gsim.taherian_2025_modified_test7_inland import Taherian2025ModifiedTest7Inland as A7i
from openquake.hazardlib.gsim.taherian_2025_modified_test7_offshore import Taherian2025ModifiedTest7Offshore as A7o
DT=np.dtype([('mag','f8'),('rjb','f8'),('rrup','f8'),('hypo_depth','f8'),('rake','f8'),('vs30','f8'),('vs30measured','bool'),('region','i4'),('sids','i4')])
def ev(g,imt,M,R):
    c=np.recarray((1,),dtype=DT); c.mag=M;c.rjb=R;c.rrup=R;c.hypo_depth=10.;c.rake=-90.;c.vs30=760.;c.vs30measured=True;c.region=0;c.sids=0
    m=np.zeros((1,1));s=np.zeros_like(m);t=np.zeros_like(m);p=np.zeros_like(m)
    with contextlib.redirect_stdout(io.StringIO()): g.compute(c,[imt],m,s,t,p)
    return float(np.exp(m[0,0]))
for n,(g6,g7) in {'inland':(A6i(),A7i()),'offshore':(A6o(),A7o())}.items():
    print(n,'SA(0.1s) g, Rjb=10 km  |  50 km')
    for M in (6,7,7.5,8,8.5):
        print(f'  Mw{M}: test6 {ev(g6,SA(.1),M,10):.3f}/{ev(g6,SA(.1),M,50):.3f}   test7 {ev(g7,SA(.1),M,10):.3f}/{ev(g7,SA(.1),M,50):.3f}   PGA test7 {ev(g7,PGA(),M,10):.3f}')
