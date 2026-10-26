import argparse
from src.finite_experiment import run
if __name__ == '__main__':
    p=argparse.ArgumentParser(description='Run the finite filtering experiment.')
    p.add_argument('--config',default='configs/finite.json')
    p.add_argument('--out',required=True,help='New output directory; existing runs are never overwritten.')
    a=p.parse_args();run(a.config,a.out)
