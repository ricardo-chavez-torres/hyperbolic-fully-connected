from __future__ import division
from __future__ import print_function

import datetime
import json
import logging
import os
import pickle
import time

import numpy as np
import optimizers
import torch
from config import parser
from models.base_models import NCModel, LPModel
from utils.data_utils import load_data
from utils.train_utils import get_dir_name, format_metrics


def train(args):
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if int(args.double_precision):
        torch.set_default_dtype(torch.float64)
    if int(args.cuda) >= 0:
        torch.cuda.manual_seed(args.seed)
    args.device = 'cuda:' + str(args.cuda) if int(args.cuda) >= 0 else 'cpu'
    args.patience = args.epochs if not args.patience else  int(args.patience)
    logging.getLogger().setLevel(logging.INFO)
    if args.save:
        if not args.save_dir:
            dt = datetime.datetime.now()
            date = f"{dt.year}_{dt.month}_{dt.day}"
            models_dir = os.path.join(os.environ['LOG_DIR'], args.task, date)
            save_dir = get_dir_name(models_dir)
        else:
            save_dir = args.save_dir
        logging.basicConfig(level=logging.INFO,
                            handlers=[
                                logging.FileHandler(os.path.join(save_dir, 'log.txt')),
                                logging.StreamHandler()
                            ])

    logging.info(f'Using: {args.device}')
    logging.info("Using seed {}.".format(args.seed))

    # Load data
    data = load_data(args, os.path.join(os.environ['DATAPATH'], args.dataset))
    args.n_nodes, args.feat_dim = data['features'].shape
    if args.task == 'nc':
        Model = NCModel
        args.n_classes = int(data['labels'].max() + 1)
        logging.info(f'Num classes: {args.n_classes}')
    else:
        args.nb_false_edges = len(data['train_edges_false'])
        args.nb_edges = len(data['train_edges'])
        if args.task == 'lp':
            Model = LPModel
        else:
            Model = RECModel
            # No validation for reconstruction task
            args.eval_freq = args.epochs + 1

    if not args.lr_reduce_freq:
        args.lr_reduce_freq = args.epochs

    # Model and optimizer
    model = Model(args)
    if args.bias_scaling is None:  # the flag parser turns the value "none" into None
        args.bias_scaling = 'none'
    if args.linear_variant == 'ours':  # hyperplane displacement ablation (FGG-LNN layers and MLR decoder)
        for module in model.modules():
            if hasattr(module, 'bias_scaling'):
                module.bias_scaling = args.bias_scaling
    elif args.bias_scaling != 'div_norm':
        raise ValueError('--bias-scaling applies only to --linear-variant ours')
    logging.info(str(model))
    optimizer = getattr(optimizers, args.optimizer)(params=model.parameters(), lr=args.lr,
                                                    weight_decay=args.weight_decay)
    lr_scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=int(args.lr_reduce_freq),
        gamma=float(args.gamma)
    )
    tot_params = sum([np.prod(p.size()) for p in model.parameters()])
    logging.info(f"Total number of parameters: {tot_params}")
    if args.cuda is not None and int(args.cuda) >= 0 :
        os.environ['CUDA_VISIBLE_DEVICES'] = str(args.cuda)
        model = model.to(args.device)
        for x, val in data.items():
            if torch.is_tensor(data[x]):
                data[x] = data[x].to(args.device)
    # Train model
    t_total = time.time()
    counter = 0
    best_val_metrics = model.init_metric_dict()
    best_test_metrics = None
    best_emb = None
    best_epoch, time_to_best = 0, 0.0
    for epoch in range(args.epochs):
        t = time.time()
        model.train()
        optimizer.zero_grad()
        embeddings = model.encode(data['features'], data['adj_train_norm'])
        train_metrics = model.compute_metrics(embeddings, data, 'train')
        train_metrics['loss'].backward()
        if args.grad_clip is not None:
            max_norm = float(args.grad_clip)
            all_params = list(model.parameters())
            for param in all_params:
                torch.nn.utils.clip_grad_norm_(param, max_norm)
        optimizer.step()
        lr_scheduler.step()
        if (epoch + 1) % args.log_freq == 0:
            logging.info(" ".join(['Epoch: {:04d}'.format(epoch + 1),
                                    'lr: {}'.format(lr_scheduler.get_lr()[0]),
                                    format_metrics(train_metrics, 'train'),
                                    'time: {:.4f}s'.format(time.time() - t)
                                    ]))
        if (epoch + 1) % args.eval_freq == 0:
            model.eval()
            embeddings = model.encode(data['features'], data['adj_train_norm'])
            val_metrics = model.compute_metrics(embeddings, data, 'val')
            if (epoch + 1) % args.log_freq == 0:
                logging.info(" ".join(['Epoch: {:04d}'.format(epoch + 1), format_metrics(val_metrics, 'val')]))
            if model.has_improved(best_val_metrics, val_metrics):
                best_test_metrics = model.compute_metrics(embeddings, data, 'test')
                best_emb = embeddings.cpu()
                if args.save:
                    np.save(os.path.join(save_dir, 'embeddings.npy'), best_emb.detach().numpy())
                best_val_metrics = val_metrics
                best_epoch, time_to_best = epoch + 1, time.time() - t_total
                counter = 0
            else:
                counter += 1
                if counter == args.patience and epoch > args.min_epochs:
                    logging.info("Early stopping")
                    break
                elif counter >= 500:
                    logging.info("Early stopping")
                    break

    logging.info("Optimization Finished!")
    logging.info("Total time elapsed: {:.4f}s".format(time.time() - t_total))
    if not best_test_metrics:
        model.eval()
        best_emb = model.encode(data['features'], data['adj_train_norm'])
        best_test_metrics = model.compute_metrics(best_emb, data, 'test')
    val_line = " ".join(["Val set results:", format_metrics(best_val_metrics, 'val')])
    test_line = " ".join(["Test set results:", format_metrics(best_test_metrics, 'test')])
    logging.info(val_line)
    logging.info(test_line)

    if args.results_jsonl:
        floats = lambda metrics: {k: float(v) for k, v in metrics.items()}
        record = {
            "dataset": args.dataset, "task": args.task, "linear_variant": args.linear_variant,
            "decoder_variant": args.decoder_variant, "bias_scaling": args.bias_scaling, "manifold": args.manifold, "seed": args.seed,
            "lr": args.lr, "dropout": args.dropout, "weight_decay": args.weight_decay,
            "num_layers": args.num_layers, "dim": args.dim,
            "grad_clip": None if args.grad_clip in (None, "None") else float(args.grad_clip),
            "c": "learnable" if args.c in (None, "None") else float(args.c), "normalize_feats": args.normalize_feats,
            "num_params": int(tot_params), "epochs_run": epoch + 1, "best_epoch": best_epoch,
            "time_to_best_s": time_to_best, "total_time_s": time.time() - t_total,
            "val": floats(best_val_metrics), "test": floats(best_test_metrics),
        }
        with open(args.results_jsonl, "a") as f:
            f.write(json.dumps(record) + "\n")
        return

    # Write results to txt file
    task_label = "NC" if args.task == "nc" else "LP"
    encoder_label = f"{args.linear_variant} encoder"
    decoder_label = f"{args.decoder_variant} decoder"
    header = f"{args.dataset} {task_label} | {encoder_label} + {decoder_label} | seed={args.seed}"
    separator = "=" * len(header)
    total_time = time.time() - t_total
    results_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.txt")
    with open(results_path, "a") as f:
        f.write(f"{separator}\n")
        f.write(f"  {header}\n")
        f.write(f"{separator}\n")
        f.write(f"Using: {args.device}\n")
        f.write(f"Using seed {args.seed}.\n")
        f.write(f"Num classes: {args.n_classes}\n") if args.task == 'nc' else None
        f.write(f"{model}\n")
        f.write(f"Total number of parameters: {tot_params}\n")
        f.write(f"Learning rate: {args.lr}\n")
        f.write(f"Curvature: {'learnable' if args.c is None else f'fixed ({args.c})'}\n")
        if counter == args.patience:
            f.write("Early stopping\n")
        f.write("Optimization Finished!\n")
        f.write(f"Total time elapsed: {total_time:.4f}s\n")
        f.write(f"{val_line}\n")
        f.write(f"{test_line}\n")
        f.write("\n")

    if args.save:
        np.save(os.path.join(save_dir, 'embeddings.npy'), best_emb.cpu().detach().numpy())
        if hasattr(model.encoder, 'att_adj'):
            filename = os.path.join(save_dir, args.dataset + '_att_adj.p')
            pickle.dump(model.encoder.att_adj.cpu().to_dense(), open(filename, 'wb'))
            print('Dumped attention adj: ' + filename)

        json.dump(vars(args), open(os.path.join(save_dir, 'config.json'), 'w'))
        torch.save(model.state_dict(), os.path.join(save_dir, 'model.pth'))
        logging.info(f"Saved model in {save_dir}")

if __name__ == '__main__':
    args = parser.parse_args()
    train(args)
