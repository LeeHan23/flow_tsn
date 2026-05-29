import argparse
import os
import time
import shutil
import torch
import torchvision
import torch.nn.parallel
import torch.backends.cudnn as cudnn
import torch.optim
import re
from torch import nn
from torch.nn.utils import clip_grad_norm
import matplotlib.pyplot as plt
from dataset import TSNDataSet
from models import TSN, TSN_HMCQU
from transforms import *
from opts import parser
import itertools
import numpy as np
from sklearn import metrics
from torch.utils.data import WeightedRandomSampler
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score, roc_curve

os.environ['CUDA_LAUNCH_BLOCKING'] = '1'

best_prec1 = 0

def get_cls_weights(train_list_path):
    # Split the text into lines
    y = []
    
    with open(train_list_path, 'r') as file:
        # Extract the last number from each line and store them in a list
        for line in file:
            numbers = re.findall(r'\d+', line)  # Find all numbers in the line
            if numbers:
                y.append(int(numbers[-1]))  # Add the last number to the list
                
    print(y)
    # Count number of occurrences of each class
    class_counts = np.bincount(np.asarray(y))
    # Calculate weights
    weights = 1. / torch.tensor(class_counts, dtype=torch.float)
    # Assign weights to each sample
    samples_weights = weights[y]
    sampler = WeightedRandomSampler(weights=samples_weights, num_samples=len(samples_weights), replacement=True)
    return sampler

def main():
    global args, best_prec1
    args = parser.parse_args()

    if args.dataset == 'mimic':
        num_class = 1
    elif args.dataset == 'hmdb51':
        num_class = 51
    elif args.dataset == 'HMCQU':
        num_class = 2
    else:
        raise ValueError('Unknown dataset '+args.dataset)

    model = TSN_HMCQU(num_class, args.num_segments, args.modality,
                base_model=args.arch,
                consensus_type=args.consensus_type, dropout=args.dropout, partial_bn=not args.no_partialbn)
    print(args.num_segments)
    print(args.consensus_type)
    print(args.dropout)
    print(not args.no_partialbn)

    crop_size = model.crop_size
    scale_size = model.scale_size
    input_mean = model.input_mean
    input_std = model.input_std
    train_augmentation = model.get_augmentation()
    model = torch.nn.DataParallel(model, device_ids=args.gpus).cuda()

    if args.resume:
        if os.path.isfile(args.resume):
            print(("=> loading checkpoint '{}'".format(args.resume)))
            checkpoint = torch.load(args.resume)
            args.start_epoch = checkpoint['epoch']
            best_prec1 = checkpoint['best_prec1']
            model.load_state_dict(checkpoint['state_dict'])

            print(("=> loaded checkpoint '{}' (epoch {})"
                  .format(args.evaluate, checkpoint['epoch'])))
        else:
            print(("=> no checkpoint found at '{}'".format(args.resume)))

    cudnn.benchmark = True
    print(model)

    # Data loading code
    if args.modality != 'RGBDiff':
        normalize = GroupNormalize(input_mean, input_std)
    else:
        normalize = IdentityTransform()

    if args.modality == 'RGB':
        data_length = 1
    elif args.modality in ['Flow', 'RGBDiff']:
        data_length = 5
    
    sampler = None
    
    # 1. Calculate weights to balance the classes
    print(f"Counting classes in {args.train_list}...")
    train_labels = []
    
    # Safely read the labels from the list file
    with open(args.train_list, 'r') as f:
        for line in f:
            parts = line.strip().split(' ')
            if len(parts) >= 3:
                try:
                    train_labels.append(int(parts[-1]))
                except ValueError:
                    continue 
            
    train_labels = np.array(train_labels)
    
    unique_labels = np.unique(train_labels)
    if len(unique_labels) < 2:
        print("⚠️ WARNING: Only one class found. Cannot use WeightedRandomSampler.")
        sampler = None
        shuffle_mode = True
    else:
        # Calculate weights based on the inverse of class frequency
        class_sample_count = np.array([len(np.where(train_labels == t)[0]) for t in unique_labels])
        weight = 1. / class_sample_count
        samples_weight = np.array([weight[t] for t in train_labels])
        samples_weight = torch.from_numpy(samples_weight).double()
        
        # 2. Create the WeightedRandomSampler
        sampler = torch.utils.data.sampler.WeightedRandomSampler(samples_weight, len(samples_weight))
        print(f"✅ WeightedRandomSampler enabled. Class counts: {class_sample_count}")
        shuffle_mode = False 

    # 3. Define the training transformation pipeline
    input_size = model.module.input_size
    train_augmentation = torchvision.transforms.Compose([
        GroupMultiScaleCrop(input_size, [1, .875, .75, .66]),
        GroupRandomHorizontalFlip(is_flow=(args.modality == 'Flow')),
        Stack(roll=args.arch == 'BNInception'),
        ToTorchFormatTensor(div=args.arch != 'BNInception'),
        normalize,
    ])
    
    _project_root = os.path.dirname(os.path.abspath(__file__))
    if args.modality == 'RGB' or args.modality == 'RGBDiff':
        data_path = os.path.join(_project_root, "mimic_frames")
    elif args.modality == 'Flow':
        data_path = os.path.join(_project_root, "mimic_flow")
    else:
        raise ValueError("Unknown modality: " + args.modality)

    # 4. Create the DataLoader
    train_loader = torch.utils.data.DataLoader(
        TSNDataSet(data_path, args.train_list, num_segments=args.num_segments,
                   new_length=data_length,
                   modality=args.modality,
                   image_tmpl="img_{:05d}.jpg" if args.modality in ["RGB", "RGBDiff"] else args.flow_prefix+"{}_{:05d}.jpg",
                   transform=train_augmentation),
        batch_size=args.batch_size, shuffle=shuffle_mode, num_workers=args.workers, pin_memory=True,
        sampler=sampler)
        
    val_loader = torch.utils.data.DataLoader(
        TSNDataSet(data_path, args.val_list, num_segments=args.num_segments,
                   new_length=data_length,
                   modality=args.modality,
                   image_tmpl="img_{:05d}.jpg" if args.modality in ["RGB", "RGBDiff"] else args.flow_prefix+"{}_{:05d}.jpg",
                   random_shift=False,
                   transform=torchvision.transforms.Compose([
                       # --- FIX: Changed scale_size to crop_size to stop zooming ---
                       GroupScale(int(crop_size)),
                       GroupCenterCrop(crop_size),
                       Stack(roll=args.arch == 'BNInception'),
                       ToTorchFormatTensor(div=args.arch != 'BNInception'),
                       normalize,
                   ])),
        batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=True)

    # define loss function (criterion) and optimizer
    if args.loss_type == 'nll':
        # For BCEWithLogitsLoss (Binary Classification), we only need ONE weight:
        # the ratio of Negative Samples / Positive Samples. 
        # Based on your dataset, this is roughly 5.48.
        pos_weight = torch.tensor([1.0]).cuda()
            
        # Pass the weight INTO the loss function using the pos_weight argument!
        criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight).cuda()
            
        print(f"[*] Initialized BCEWithLogitsLoss with positive weight: {pos_weight.item()}")
    else:
        raise ValueError("Unknown loss type")

    print("--- Using Adam optimizer ---")
    optimizer = torch.optim.Adam(model.parameters(),
                                 args.lr,
                                 weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    if args.evaluate:
        validate(val_loader, model, criterion, 0)
        return

    for epoch in range(args.start_epoch, args.epochs):
        train(train_loader, model, criterion, optimizer, epoch)
        scheduler.step()

        if (epoch + 1) % args.eval_freq == 0 or epoch == args.epochs - 1:
            prec1 = validate(val_loader, model, criterion, (epoch + 1) * len(train_loader))

            # remember best prec@1 and save checkpoint
            is_best = prec1 > best_prec1
            best_prec1 = max(prec1, best_prec1)
            save_checkpoint({
                'epoch': epoch + 1,
                'arch': args.arch,
                'state_dict': model.state_dict(),
                'best_prec1': best_prec1,
            }, is_best)

def train(train_loader, model, criterion, optimizer, epoch):
    batch_time = AverageMeter()
    data_time = AverageMeter()
    losses = AverageMeter()
    top1 = AverageMeter()
    top5 = AverageMeter()

    if args.no_partialbn:
        model.module.partialBN(False)
    else:
        model.module.partialBN(True)

    # switch to train mode
    model.train()
    
    # --- ADDED: Gradient Accumulation - Zero out gradients before the loop starts ---
    optimizer.zero_grad()
    accumulation_steps = 8 # Batch Size 2 * 8 Steps = Effective Batch Size of 16

    end = time.time()
    correct = 0
    all_example = 0
    dir_name = "final"

    # Check if the directory does not exist
    if not os.path.exists(dir_name):
        # Create the directory
        os.makedirs(dir_name)
        print(f"The directory '{dir_name}' has been created.")
    
    f_output_lable_train = open('final/f_output_lable_train'+str(epoch)+'.txt', 'a', encoding='utf-8')

    for i, (input, target) in enumerate(train_loader):

        # measure data loading time
        data_time.update(time.time() - end)

        target = target.cuda()

        input_var = torch.autograd.Variable(input)
        target_var = torch.autograd.Variable(target, requires_grad = False)

        # compute output
        output = model(input_var)
        
        # --- FIX: Reshape target_var to match output size [batch_size, 1] and make it float for BCELoss ---
        loss = criterion(output, target_var.view(-1, 1).float()) 
        
        # --- FIX: Threshold for binary classification instead of argmax ---
        predicted = (output.data > 0.5).float()
        all_example += len(target)

        # measure accuracy and record loss (Log the unscaled loss so logs look normal)
        prec1, prec5 = accuracy(output.data, target, f_output_lable_train, topk=(1,1))
        
        losses.update(loss.data, input.size(0))
        top1.update(prec1, input.size(0))
        top5.update(prec5, input.size(0))

        # --- ADDED: Gradient Accumulation - Scale the loss ---
        scaled_loss = loss / accumulation_steps
        scaled_loss.backward()

        # --- ADDED: Gradient Accumulation - Only update weights every 8 steps ---
        if (i + 1) % accumulation_steps == 0 or (i + 1) == len(train_loader):
            if args.clip_gradient is not None:
                total_norm = clip_grad_norm(model.parameters(), args.clip_gradient)
                if total_norm > args.clip_gradient:
                    print("clipping gradient: {} with coef {}".format(total_norm, args.clip_gradient / total_norm))

            optimizer.step()
            optimizer.zero_grad() # Reset for the next 8 steps

        # measure elapsed time
        batch_time.update(time.time() - end)
        end = time.time()

        if i % args.print_freq == 0:
            print(('Epoch: [{0}][{1}/{2}], lr: {lr:.5f}\t'
                  'Time {batch_time.val:.3f} ({batch_time.avg:.3f})\t'
                  'Data {data_time.val:.3f} ({data_time.avg:.3f})\t'
                  'Loss {loss.val:.4f} ({loss.avg:.4f})\t'
                  'Prec@1 {top1.val:.3f} ({top1.avg:.3f})\t'
                  'Prec@5 {top5.val:.3f} ({top5.avg:.3f})'.format(
                   epoch, i, len(train_loader), batch_time=batch_time,
                   data_time=data_time, loss=losses, top1=top1, top5=top5, lr=optimizer.param_groups[-1]['lr'])))

def validate(val_loader, model, criterion, iter, logger=None):
    batch_time = AverageMeter()
    losses = AverageMeter()
    top1 = AverageMeter()
    top5 = AverageMeter()

    # switch to evaluate mode
    model.eval()

    end = time.time()
    correct = 0
    all_example = 0
    all_pred = []
    all_target = []
    all_scores= []
    for i, (input, target) in enumerate(val_loader):
        target = target.cuda()

        input_var = torch.autograd.Variable(input, requires_grad = False)
        target_var = torch.autograd.Variable(target.long(), requires_grad = False)

        # compute output
        output = model(input_var)
        
        # --- FIX: Reshape validation target to match output size [batch_size, 1] ---
        loss = criterion(output.float(), target_var.view(-1, 1).float())

        # --- FIX: Threshold for binary classification ---
        predicted = (output.data.cpu() > 0.5).float().reshape(-1).detach().numpy()

        scores = torch.sigmoid(output).data.cpu().numpy().flatten()
        
        all_example += len(target)

        # measure accuracy and record loss
        prec, output_acc = accuracy_valid(output.data, target, topk=(1,1))
        
        all_pred.extend(predicted)
        all_target.extend(output_acc[0].data.cpu().numpy())
        all_scores.extend(scores)

        losses.update(loss.item(), input.size(0))
        top1.update(prec[0], input.size(0))
        top5.update(prec[1], input.size(0))

        if args.clip_gradient is not None:
            total_norm = clip_grad_norm(model.parameters(), args.clip_gradient)
            if total_norm > args.clip_gradient:
                print("clipping gradient: {} with coef {}".format(total_norm, args.clip_gradient / total_norm))

        # measure elapsed time
        batch_time.update(time.time() - end)
        end = time.time()

        if i % args.print_freq == 0:
            print(('Test: [{0}/{1}]\t'
                  'Time {batch_time.val:.3f} ({batch_time.avg:.3f})\t'
                  'Loss {loss.val:.4f} ({loss.avg:.4f})\t'
                  'Prec@1 {top1.val:.3f} ({top1.avg:.3f})\t'
                  'Prec@5 {top5.val:.3f} ({top5.avg:.3f})'.format(
                   i, len(val_loader), batch_time=batch_time, loss=losses,
                   top1=top1, top5=top5)))

    print(('Testing Results: Prec@1 {top1.avg:.3f} Prec@5 {top5.avg:.3f} Loss {loss.avg:.5f}'
          .format(top1=top1, top5=top5, loss=losses)))

    #1. Create Confusion Matrix
    cm_default = confusion_matrix(all_target, all_pred)
    tn_d, fp_d, fn_d, tp_d =cm_default.ravel()

    acc_default = (tp_d + tn_d) / (tp_d + tn_d + fp_d + fn_d)
    sens_default = tp_d / (tp_d + fp_d) if (tp_d + fp_d) > 0 else 0.0
    spec_default = tn_d / (tn_d + fp_d) if (tn_d + fp_d) > 0 else 0.0
    f1_default = metrics.f1_score(all_target, all_pred)

    # 2. Calculate Metrics
    if len(np.unique(all_target)) > 1:
        auc_metric = roc_auc_score(all_target, all_scores)

        # Calculate ROC curve to find the best threshold
        fpr, tpr, thresholds = roc_curve(all_target, all_scores)

        # Youden's J statistic calculates the best balance between TPR and FPR 
        j_scores = tpr - fpr 
        best_idx = np.argmax(j_scores)
        best_threshold = thresholds[best_idx]
        
        # --- NEW PLOTTING CODE FOR YOUR SLIDES ---
        plt.figure(figsize=(8, 8))
        plt.plot(fpr, tpr, color='#9b59b6', lw=3, label='ROC Curve (AUC = %0.4f)' % auc_metric)
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Guess')
        
        # Highlight the optimal threshold
        plt.scatter(fpr[best_idx], tpr[best_idx], s=150, color='#e74c3c', zorder=5, 
                    label=f'Optimal Threshold ({best_threshold:.4f})')
        plt.vlines(fpr[best_idx], 0, tpr[best_idx], linestyle=':', color='#e74c3c')
        plt.hlines(tpr[best_idx], 0, fpr[best_idx], linestyle=':', color='#e74c3c')

        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate (1 - Specificity)', fontsize=14, weight='bold')
        plt.ylabel('True Positive Rate (Sensitivity)', fontsize=14, weight='bold')
        plt.title('MIMIC Validation ROC Curve', fontsize=18, weight='bold', pad=20)
        plt.legend(loc="lower right", fontsize=12)
        plt.tight_layout()
        
        # Save the real curve to your folder!
        plt.savefig('real_roc_curve.png', dpi=300)
        print("✅ Saved real ROC curve to real_roc_curve.png")
        plt.close()
        # -----------------------------------------

    else:
        auc_metric = float('nan')
        best_threshold = 0.5 # Fallback

    #3. Apply Optimal Threshold 
    # Recalculate predictions using our new mathematically perfect threshold 
    optimal_preds = (np.array(all_scores) >= best_threshold).astype(int)

    cm_opt = confusion_matrix(all_target, optimal_preds)
    tn_o, fp_o, fn_o, tp_o = cm_opt.ravel()

    acc_opt = (tp_o + tn_o) / (tp_o + tn_o + fp_o + fn_o)
    sens_opt = tp_o / (tp_o + fn_o) if (tp_o + fn_o) > 0 else 0.0
    spec_opt = tn_o / (tn_o + fp_o) if (tn_o + fp_o) > 0 else 0.0
    f1_opt = metrics.f1_score(all_target, optimal_preds)

    # 4. Print Everything Cleanly
    print("\n" + "="*50)
    print(f"🎯 EVALUATION METRICS (AUC: {auc_metric:.4f})")
    print("="*50)
    print(f"Default Threshold (0.5000):")
    print(f"  Accuracy:    {acc_default:.4f}")
    print(f"  Sensitivity: {sens_default:.4f} (Missed {fn_d} Class 1s)")
    print(f"  Specificity: {spec_default:.4f}")
    print(f"  F1-Score:    {f1_default:.4f}")
    print(f"  Confusion Matrix:\n{cm_default}\n")
        
    print("-" * 50)
        
    print(f"Optimal Threshold ({best_threshold:.4f}):")
    print(f"  Accuracy:    {acc_opt:.4f}")
    print(f"  Sensitivity: {sens_opt:.4f} (Missed {fn_o} Class 1s)")
    print(f"  Specificity: {spec_opt:.4f}")
    print(f"  F1-Score:    {f1_opt:.4f}")
    print(f"  Confusion Matrix:\n{cm_opt}")
    print("="*50 + "\n")
    
    names = np.arange(0,2)
    plt.figure(figsize=(8, 10))
    plot_confusion_matrix(cm_opt, names, normalize=False, title=f'CM at Threshold {best_threshold:.2f}')
    name = 'confusion_matrix/' + str(iter)+'_cm.jpg'
    #plt.show()
    #plt.savefig(name)

    return top1.avg

def save_checkpoint(state, is_best, filename='checkpoint.pth.tar'):
    dir_name = "check_point"
    epoch = str(state['epoch'])
    print(epoch)
    # Check if the directory does not exist
    if not os.path.exists(dir_name):
        # Create the directory
        os.makedirs(dir_name)
        print(f"The directory '{dir_name}' has been created.")
        
    filename = '_'.join((args.snapshot_pref, args.modality.lower(), "epoch",epoch,filename))
    filename = "check_point/" + filename
    torch.save(state, filename)
    if is_best:
        best_name = '_'.join((args.snapshot_pref, args.modality.lower(), 'model_best.pth.tar'))
        best_name = "check_point/" + best_name
        # --- BUG 2 FIXED: Changed ships to shutil ---
        shutil.copyfile(filename, best_name)

class AverageMeter(object):
    """Computes and stores the average and current value"""
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

def adjust_learning_rate(optimizer, epoch, lr_steps):
    """Sets the learning rate to the initial LR decayed by 10 every 30 epochs"""
    decay = 0.1 ** (sum(epoch >= np.array(lr_steps)))
    lr = args.lr * decay
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr

def accracy_class(correct, total,target,num_class):
    acc_str = 'Accuracy: %f' % (sum(correct) / sum(total))
    for acc_idx in range(len(num_class)):
        try:
            acc = correct[acc_idx] / total[acc_idx]
        except:
            acc = 0
        finally:
            acc_str += '\tclassID:%d\tacc:%f\t' % (acc_idx + 1, acc)

# --- FIX: Completely rewrote accuracy to handle Binary Outputs (Sigmoid) ---
def accuracy(output, target, f_output_lable_train, topk=(1,) ):
    """Computes binary accuracy for Sigmoid outputs"""
    batch_size = target.size(0)
    
    # Threshold the sigmoid probabilities at 0.5 to get class 0 or 1
    pred = (output > 0.5).float()
    target_view = target.view(-1, 1).float()
    
    # Count how many match
    correct = pred.eq(target_view).sum().item()
    acc = (correct / batch_size) * 100.0
    
    # Write to file (keeping your original logging logic)
    f_output_lable_train.writelines(str(output.data.cpu().numpy()) + '\n')
    f_output_lable_train.writelines(str(target.data.cpu().numpy()) + '\n')
    
    # Return accuracy for both top1 and top5 so your logging loop doesn't break
    # Using torch.tensor so it stays compatible with AverageMeter
    return [torch.tensor(acc).cuda(), torch.tensor(acc).cuda()]

def plot_confusion_matrix(cm, classes,
                          normalize=True,
                          title='CONFUSION MATRIX BEFORE LATE FUSION ',
                          cmap=plt.cm.Blues):
    """
    This function prints and plots the confusion matrix.
    Normalization can be applied by setting `normalize=True`.
    """
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=0)[:, np.newaxis]
        print("Normalized confusion matrix")
    else:
        print('Confusion matrix, without normalization')

    print(cm)

    plt.imshow(cm, interpolation='nearest', cmap=cmap)
    plt.title(title)
    plt.colorbar(fraction=0.046, pad=0.04)
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, rotation=45)
    plt.yticks(tick_marks, classes)

    fmt = '.2f' if normalize else 'd'
    thresh = cm.max() / 2.
    for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
        plt.text(j, i, format(cm[i, j], fmt),
                 horizontalalignment="center",
                 color="white" if cm[i, j] > thresh else "black")

    plt.tight_layout()
    plt.ylabel('True label')
    plt.xlabel('Predicted label')

# --- FIX: Completely rewrote accuracy_valid to handle Binary Outputs (Sigmoid) ---
def accuracy_valid(output, target, topk=(1,)):
    """Computes binary accuracy for validation Sigmoid outputs"""
    f_output_lable_test = open('final/f_output_lable_test.txt', 'a', encoding='utf-8')
    batch_size = target.size(0)
    
    # Threshold the sigmoid probabilities at 0.5
    pred = (output > 0.5).float()
    target_view = target.view(-1, 1).float()
    
    f_output_lable_test.writelines(str(pred.data.cpu().numpy()) + '\n')
    f_output_lable_test.writelines(str(target.data.cpu().numpy()) + '\n')

    # Calculate Accuracy
    correct = pred.eq(target_view).sum().item()
    acc = (correct / batch_size) * 100.0
    
    # Returning in the exact format your validate function expects
    res = [torch.tensor(acc).cuda(), torch.tensor(acc).cuda()]
    return res, [target.view(-1).cpu(), pred.view(-1).cpu()]

if __name__ == '__main__':
    main()
