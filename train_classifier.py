import mlflow
import torch

from src.config import load_config
from src.config.argparse import parse_args
from src.logger import get_logger, setup_logging
from src.get_device import get_device
from src.models.classifiers import initialize_model
from src.train.classifier.loop import train

from src.train.classifier.dataloader import load_dataloaders

def main() -> None:
    setup_logging()
    logger = get_logger()
    args = parse_args()
    device = get_device(args.device)
    conf = load_config(args.config)

    model = initialize_model(device, args.model_arch, args.model, args.list_model_archs)

    train_loader, val_loader = load_dataloaders(conf.general, args.workers, model, device)

    if args.dry_run:
        logger.info("Dry run complete")
        return

    train(model, train_loader, val_loader, device, args, conf)


if __name__ == "__main__":
    main()
