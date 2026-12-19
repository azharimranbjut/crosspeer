"""Reproduce the complete evaluation into temporary storage and compare the archive."""
import experiment as ex
import tempfile, subprocess, sys
from pathlib import Path
import numpy as np
import pandas as pd
def verify(root):
    r=pd.read_csv(root/'runs.csv')
    assert len(r)==40*(19+7*9) and r.rep.nunique()==40
    assert not r.duplicated(['rep','method','scenario']).any()
    a=r.query('scenario=="aligned" and method=="CrossPeer"').sort_values('rep')
    assert (a['count']==27648).all() and (a.positive==1536).all()
    assert (a.tp.sum(),a.fp.sum(),a.alerts.sum())==(44467,9287,53754)
    for col,expect in dict(W=.9708,AP=.8395,precision=.8279,recall=.7237,F1=.7720).items():
        assert np.isclose(a[col].mean(),expect,atol=.00005,rtol=0.)
    z=r.query('scenario=="common" and method=="CrossPeer"').sort_values('rep')
    np.testing.assert_array_equal(a.alerts.values,z.alerts.values)
    np.testing.assert_allclose(a.recall.values,z.focal_rate.values)
    u=r.query('scenario=="aligned"').pivot(index='rep',columns='method',values='W')
    np.testing.assert_array_equal(u.Energy.values,u.Late.values)
    assert (u.Service==.5).all()
    pos=r.positive>0
    assert r.loc[~pos,'AP'].isna().all()
    np.testing.assert_allclose(r.loc[pos,'F1'],(2*r.tp/(r.alerts+r.positive))[pos])
    v=pd.read_csv(root/'validation.csv')
    assert (v.K==8).sum()==39 and (v.K==32).sum()==1
    np.testing.assert_allclose(v[['mse_8','mse_32','mse_64']].min(axis=1),v.MSE)
    print('Archive checks passed for all counts, reported headline metrics and matched controls.')
if __name__=='__main__':
    ex.validate()
    verify(ex.OUT)
    if '--rerun' in sys.argv:
        with tempfile.TemporaryDirectory() as temp:
            subprocess.run([sys.executable,str(Path(ex.__file__).resolve()),'--out',temp],check=True)
            for f in ['validation.csv','runs.csv','summary.csv']:
                pd.testing.assert_frame_equal(pd.read_csv(Path(temp)/f),pd.read_csv(ex.OUT/f),atol=1e-9,rtol=1e-9)
            print('Reproduced the archived evaluation and all summaries.')
