# Run several hypotheses in turn (each one also runs alone: run_hyp<N>.py). python run_all_hypotheses.py --help
import sys

import hyp_common

if __name__ == "__main__":
    sys.exit(hyp_common.main_all())
