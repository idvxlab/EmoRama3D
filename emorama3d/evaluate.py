"""Command-line OOF evaluation; also used by paper_benchmarks.py."""
import argparse
from .config import load_config
from .evaluation import evaluate_plan

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default='configs/base.yaml'); p.add_argument('--project-root')
    p.add_argument('--plan',required=True); p.add_argument('--output-dir',required=True)
    a=p.parse_args(); evaluate_plan(load_config(a.config,a.project_root),a.plan,a.output_dir)

if __name__=='__main__': main()
