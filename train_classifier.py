import mlflow
import torch

from src.config import load_config
from src.config.argparse import parse_args
from src.logger import get_logger, setup_logging
from src.get_device import get_device
from src.models.classifiers import initialize_model
from src.train.classifier.loop import train
from src.train.classifier.loop_multilabel import train_multilabel

from src.train.classifier.dataloader import load_dataloaders
from src.train.classifier.dataloader_multilabel import load_dataloaders_multilabel

def check_dry_run(dry_run: bool):
    logger = get_logger()
    if dry_run:
        logger.info("Dry run complete")
        exit(0)

def main() -> None:
    setup_logging()
    logger = get_logger()
    args = parse_args()
    device = get_device(args.device)
    conf = load_config(args.config)

    model = initialize_model(device, args.model_arch, args.model, args.list_model_archs)

    if model.label_format == "SingleLabel":
        train_loader, val_loader = load_dataloaders(conf.general, args.workers, model, device)
        check_dry_run(args.dry_run)
        train(model, train_loader, val_loader, device, args, conf)
    elif model.label_format == "MultiLabel":
        train_loader, val_loader = load_dataloaders_multilabel(conf.general, args.workers, model, device)
        check_dry_run(args.dry_run)
        train_multilabel(model, train_loader, val_loader, device, args, conf)
    else:
        logger.error(f"Label format unknown: {model.label_format}")





if __name__ == "__main__":
    main()
