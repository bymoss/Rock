import torch
import pandas as pd
from pathlib import Path
from datetime import datetime
from torch.utils.data import DataLoader
from torch.serialization import add_safe_globals
import timm
from tqdm.auto import tqdm
from main import CFG, RockDataset, get_transforms, seed_everything
class Config: pass
def load_model(model_path, num_classes):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = timm.create_model(CFG.MODEL, pretrained=False, num_classes=num_classes)
    add_safe_globals([Config])
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model, device


def inference(model, loader, device):
    preds = []
    with torch.no_grad():
        for imgs, _ in tqdm(loader, desc="Inference"):
            imgs = imgs.to(device)
            outputs = model(imgs)
            preds.extend(outputs.argmax(1).cpu().numpy())
    return preds


def main():
    seed_everything(CFG.SEED)

    class_labels = {0: "Andesite", 1: "Basalt", 2: "Etc", 3: "Gneiss", 4: "Granite", 5: "Mud_Sandstone",
                    6: "Weathered_Rock"}

    print("Loading test data...")
    test_df = pd.read_csv("test.csv")

    test_df["img_path"] = test_df["img_path"].apply(lambda x: str(Path("data/test") / Path(x).name))
    test_transform = get_transforms(False)
    test_dataset = RockDataset(test_df["img_path"].values, [0] * len(test_df), test_transform)
    test_loader = DataLoader(test_dataset, batch_size=CFG.BATCH_SIZE, shuffle=False, num_workers=0)
    model_dir = Path("models")
    model_files = list(model_dir.glob(f"*.pth"))

    if len(model_files) == 0:
        print("No model found")
        return
    best_model = max( model_files, key=lambda x: float(x.stem.split("_score")[-1]) )
    print("Using model:", best_model)
    model, device = load_model(best_model, num_classes=7)
    preds = inference(model, test_loader, device)
    results = pd.DataFrame({"ID": test_df["ID"], "rock_type": [class_labels[p] for p in preds]})
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = f"test_predictions_{timestamp}.csv"
    results.to_csv(output_file, index=False)
    print("Saved:", output_file)
    summary = pd.Series(preds).value_counts().sort_index()
    summary_df = pd.DataFrame({"class": [class_labels[i] for i in summary.index], "count": summary.values})
    print("\nPrediction distribution:")
    print(summary_df)


if __name__ == "__main__":
    main()
