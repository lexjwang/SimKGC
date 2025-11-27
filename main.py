import torch
import json
import torch.backends.cudnn as cudnn
from config import args
from trainer import Trainer
from logger_config import logger


def main():
    try:
        import setproctitle
        import sys
        import os
        # Set process title to the script name (e.g., wj_main_FB15k237_no_lap.py)
        setproctitle.setproctitle(os.path.basename(sys.argv[0]))
    except ImportError:
        pass


    ngpus_per_node = torch.cuda.device_count()
    cudnn.benchmark = True

    logger.info("Use {} gpus for training".format(ngpus_per_node))

    trainer = Trainer(args, ngpus_per_node=ngpus_per_node)
    logger.info('Args={}'.format(json.dumps(args.__dict__, ensure_ascii=False, indent=4)))
    trainer.train_loop()


if __name__ == '__main__':
    main()
