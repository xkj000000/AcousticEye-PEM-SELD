"""Build shared acoustic support from source-disjoint public training recordings."""
import argparse
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits
from config import AIRCOMPRESSOR_DATA_DIR
from train_joint_aircompressor import examples, CATEGORIES


def train(output):
    with threadpool_limits(2):
        x,y=examples(AIRCOMPRESSOR_DATA_DIR,range(1,126,5),np.random.default_rng(40204),augmented=True)
        mean=x.mean(0)
        scale=np.maximum(x.std(0),.01)
        z=(x-mean)/scale
        distances=cdist(z,z,'sqeuclidean')/z.shape[1]
        np.fill_diagonal(distances,np.inf)
        radii=[float(np.quantile(np.min(distances[y==key][:,y==key],axis=1),.99)*2)
               for key in range(len(CATEGORIES))]
        output.parent.mkdir(parents=True,exist_ok=True)
        temporary=output.with_suffix('.tmp')
        try:
            with temporary.open('wb') as f:
                np.savez_compressed(f,mean=mean,scale=scale,vectors=z.astype(np.float32),labels=y,
                                    radii=radii,classes=CATEGORIES)
            temporary.replace(output)
        finally:
            temporary.unlink(missing_ok=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path(__file__).with_name('models')/'industrial_support_v1.npz')
    train(parser.parse_args().output)
