"""Learn direction ownership from beam and direction-removal evidence together."""
import numpy as np
from scipy.signal import resample_poly

def evidence_features(detector,raw,candidates):
    waves=[resample_poly(raw[:,0],1,3)]
    waves.extend(resample_poly(c[2],1,3) for c in candidates)
    waves.extend(resample_poly(c[3],1,3) for c in candidates)
    scores=detector.probabilities(waves)
    count=len(candidates)
    rows=[]
    level=max(float(np.sqrt(np.mean(raw[:,0]**2))),1e-7)
    for i,candidate in enumerate(candidates):
        original,beam,without=scores[0],scores[1+i],scores[1+count+i]
        beam_level=max(float(np.sqrt(np.mean(candidate[2]**2))),1e-7)
        residual_level=max(float(np.sqrt(np.mean(candidate[3]**2))),1e-7)
        rows.append(np.r_[original,beam,without,original-without,beam-without,
                          candidate[1],np.log(beam_level/level),np.log(residual_level/level),count])
    return np.asarray(rows)
