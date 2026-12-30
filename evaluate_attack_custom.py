
import torch
import torchattacks
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


def evaluate_model(model, data_loader, attack=None, attack_name="Clean", device=None):
    model.eval()

    if device is None:
        device = next(model.parameters()).device

    y_true_all = []
    y_pred_all = []

    for images, labels in data_loader:
        images = images.to(device)
        labels = labels.to(device)

        if attack is not None:
            images = attack(images, labels)

        with torch.no_grad():
            outputs = model(images)
            predictions = outputs.argmax(dim=1)

        y_true_all.extend(labels.cpu().numpy())
        y_pred_all.extend(predictions.cpu().numpy())

    accuracy = accuracy_score(y_true_all, y_pred_all)
    precision = precision_score(y_true_all, y_pred_all, average="macro", zero_division=0)
    recall = recall_score(y_true_all, y_pred_all, average="macro", zero_division=0)
    f1 = f1_score(y_true_all, y_pred_all, average="macro", zero_division=0)

    print(f"{attack_name} | Accuracy: {accuracy * 100:.2f}% | Precision: {precision:.4f} | Recall: {recall:.4f} | F1-score: {f1:.4f}")

    return accuracy, precision, recall, f1


def fgsm_attack(model, images, labels, eps=8/255):
    attack = torchattacks.FGSM(model, eps=eps)
    return attack(images, labels)


def pgd_attack(model, images, labels, eps=8/255, alpha=2/255, steps=10):
    attack = torchattacks.PGD(model, eps=eps, alpha=alpha, steps=steps, random_start=True)
    return attack(images, labels)


def mifgsm_attack(model, images, labels, eps=8/255, alpha=2/255, steps=10, decay=1.0):
    attack = torchattacks.MIFGSM(model, eps=eps, alpha=alpha, steps=steps, decay=decay)
    return attack(images, labels)


def autoattack(model, images, labels, eps=8/255, num_classes=4):
    attack = torchattacks.AutoAttack(model, norm="Linf", eps=eps, version="standard", n_classes=num_classes)
    return attack(images, labels)


def accuracy_clean(model, data_loader, device):
    return evaluate_model(model, data_loader, attack=None, attack_name="Clean", device=device)


def accuracy_FGSM(model, data_loader, eps=8/255, device=None):
    attack = lambda images, labels: fgsm_attack(model, images, labels, eps)
    return evaluate_model(model, data_loader, attack, "FGSM", device)


def accuracy_PGD(model, data_loader, eps=8/255, alpha=2/255, steps=10, device=None):
    attack = lambda images, labels: pgd_attack(model, images, labels, eps, alpha, steps)
    return evaluate_model(model, data_loader, attack, "PGD", device)


def accuracy_MIM(model, data_loader, eps=8/255, alpha=2/255, steps=10, decay=1.0, device=None):
    attack = lambda images, labels: mifgsm_attack(model, images, labels, eps, alpha, steps, decay)
    return evaluate_model(model, data_loader, attack, "MI-FGSM", device)


def accuracy_AutoAttack(model, data_loader, num_classes=4, eps=8/255, device=None):
    attack = lambda images, labels: autoattack(model, images, labels, eps, num_classes)
    return evaluate_model(model, data_loader, attack, "AutoAttack", device)


def run_all_attacks(model, data_loader, device, num_classes=4, eps=8/255):
    results = {}

    results["Clean"] = accuracy_clean(model, data_loader, device)
    results["FGSM"] = accuracy_FGSM(model, data_loader, eps, device)
    results["PGD"] = accuracy_PGD(model, data_loader, eps, 2/255, 10, device)
    results["MI-FGSM"] = accuracy_MIM(model, data_loader, eps, 2/255, 10, 1.0, device)
    results["AutoAttack"] = accuracy_AutoAttack(model, data_loader, num_classes, eps, device)

    return results


if __name__ == "__main__":
    from torch.utils.data import DataLoader
    from torchvision import datasets, transforms
    from models.wideresnet import WideResNet
  
    parser = argparse.ArgumentParser(description='PyTorch CIFAR TRADES Adversarial Training')
    parser.add_argument('--dataset', '-d', default='bstl',
                        help='dataset choosed')
    
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    test_dir = "/kaggle/input/bstl-dataset/test"
    model_path = "./checkpoints/model-wideres-epoch10.pt"

    if args.dataset == "bstl":
        path = kagglehub.dataset_download("andrevinic/bstl-dataset")
        
        print(path)
        
        test_dir = f"{path}/test"
        
        transform = transforms.Compose([
            transforms.Resize((64, 32)),
            transforms.ToTensor()
        
        ])
        
        testset = datasets.ImageFolder(root=test_dir, transform=transform)
        
        test_loader = DataLoader(testset, batch_size=32, shuffle=False, num_workers=2)
        num_classes = len(trainset.classes)
    
    else:
        path = kagglehub.dataset_download("chandanakuntala/cropped-lisa-traffic-light-dataset")
    
        print(path)
        
        test_dir = f"{path}/cropped_lisa_1/val_1"
        
        transform = transforms.Compose([
            transforms.Resize((32, 32)),
            transforms.ToTensor()
        
        ])
        
        testset = datasets.ImageFolder(root=test_dir, transform=transform)
        
        test_loader = DataLoader(testset, batch_size=32, shuffle=False, num_workers=2)
        num_classes = len(trainset.classes)
    
    model = WideResNet(num_classes=num_classes).to(device)
    checkpoint = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint)
    model.eval()

    results = run_all_attacks(model, test_loader, device, num_classes=num_classes, eps=8/255)

    print("\nResultados finais:")
    for attack_name, metrics in results.items():
        accuracy, precision, recall, f1 = metrics
        print(f"{attack_name}: Accuracy={accuracy * 100:.2f}% | Precision={precision:.4f} | Recall={recall:.4f} | F1={f1:.4f}")
