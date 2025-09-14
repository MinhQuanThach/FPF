import torch
from scipy.optimize import linear_sum_assignment
from torch.utils import data
from torch.autograd import Variable
import torch.backends.cudnn as cudnn
from tqdm import tqdm
from datetime import datetime
import numpy as np
import random
from ultralytics import YOLO
from model.fogpassfilter import FogPassFilter_conv1, FogPassFilter_res1, FogPassFilterLoss
from dataset.paired_cityscapes import PairedCityscapes
from plot import plot_cw_sf_layer
from utils.train_config import get_arguments
from utils.optimisers import get_optimisers, get_lr_schedulers

def gram_matrix(tensor):
    """Compute Gram matrix for feature style comparison."""
    d, h, w = tensor.size()
    tensor = tensor.view(d, h * w)
    return torch.mm(tensor, tensor.t())

def make_list(x):
    """Returns the given input as a list."""
    if isinstance(x, list):
        return x
    elif isinstance(x, tuple):
        return list(x)
    else:
        return [x]

def extract_fog_factors(model, fog_filters, dataloader, device, feature_layers=[2,4], max_samples=None):
    """
    model: foil model (with forward hooks attached) in eval mode
    fog_filters: dict mapping layer->FogPassFilter module, e.g. {2: FogPassFilter1, 4: FogPassFilter2}
    dataloader: yields batches. Each batch must carry an image tensor and a domain label per image (e.g. 'CW'/'SF'/'RF').
                Adjust unpacking to your dataloader format.
    feature_layers: indices you hooked
    Returns:
      dict with keys:
        'factors_per_layer': {layer_idx: ndarray (N, D)}
        'domains': list length N of domain ids/strings
    """
    model.eval()
    for f in fog_filters.values():
        f.eval()
    # container
    factors_per_layer = {layer: [] for layer in feature_layers}
    domains_all = []

    global features  # your hook appended outputs to this dict
    count = 0

    with torch.no_grad():
        for batch in dataloader:
            # ---- adjust this unpacking depending on your loader ----
            # Example: for your PairedCityscapes loader earlier it yields:
            # cw_img, sf_img, cw_label, sf_label, _, cw_domains, sf_domains
            # But here for simplicity assume dataloader yields (imgs, domains) where imgs is Tensor (B,3,H,W)
            # and domains is list of strings like ['CW','SF','RF', ...]
            imgs, domains = batch  # <--- adapt to your dataloader
            imgs = imgs.to(device)

            # clear hooks' buffers
            for k in feature_layers:
                features[k].clear()

            _ = model(imgs)    # forward; hooks will fill features dict

            # for each hooked layer, features[k] is a list of outputs for the batch
            # adjust indexing if your hook stored differently
            for layer in feature_layers:
                # features[layer][0] might be the actual batch tensor
                feat_batch = features[layer][0]  # Tensor shape (B, C, H, W)
                B = feat_batch.size(0)
                for b in range(B):
                    g = gram_matrix(feat_batch[b].cpu())  # (C,C) numpy later
                    # get upper-triangular incl diag or not? paper uses upper triangular; include diagonal is OK
                    triu_idx = torch.triu_indices(g.shape[0], g.shape[1])
                    vec = g[triu_idx[0], triu_idx[1]].cpu().numpy()  # (C*(C+1)/2,)
                    # pass through fog filter (MLP expects torch tensor)
                    # convert back to tensor for filter
                    vec_t = torch.from_numpy(vec).unsqueeze(0).to(device).float()
                    with torch.no_grad():
                        emb = fog_filters[layer](vec_t)  # shape (1, D)
                    factors_per_layer[layer].append(emb.squeeze(0).cpu().numpy())

            domains_all.extend(list(domains))  # extend domain labels
            count += len(domains)
            if max_samples and count >= max_samples:
                break

    # convert lists -> arrays
    for layer in feature_layers:
        factors_per_layer[layer] = np.vstack(factors_per_layer[layer])  # (N, D)
    return {'factors_per_layer': factors_per_layer, 'domains': domains_all}

def main():
    args = get_arguments()

    model = YOLO('yolov8n.pt').model
    model.load_state_dict(torch.load('cityscapes_finetuned.pth'), strict=True)
    model.train()
    model.to(args.gpu)

    # Set random seeds for reproducibility
    random.seed(args.random_seed)
    np.random.seed(args.random_seed)
    torch.manual_seed(args.random_seed)
    torch.cuda.manual_seed_all(args.random_seed)
    torch.backends.cudnn.deterministic = True

    # Enable CuDNN
    cudnn.enabled = True

    # Initialize fog-pass filters (adjust input sizes based on YOLOv8n backbone)
    FogPassFilter1 = FogPassFilter_conv1(528)
    FogPassFilter2 = FogPassFilter_res1(2080)
    FogPassFilter1_optimizer = torch.optim.Adam(FogPassFilter1.parameters(), lr=1e-4)
    FogPassFilter2_optimizer = torch.optim.Adam(FogPassFilter2.parameters(), lr=1e-4)
    FogPassFilter1.to(args.gpu)
    FogPassFilter2.to(args.gpu)
    fogpassfilter_loss = FogPassFilterLoss(margin=0.1)

    all_factors = {
        'layer0': {'CW': [], 'SF': []},  # corresponds to your 'layer0' mapping in code
        'layer1': {'CW': [], 'SF': []}
    }

    # Data loaders
    cwsf_dataset = PairedCityscapes(args.data_dir, set=args.set, max_iters=args.num_steps * args.batch_size, img_size=args.img_size)
    cwsf_loader = data.DataLoader(
        cwsf_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True, collate_fn=cwsf_dataset.collate_fn
    )

    cwsf_loader_iter = iter(cwsf_loader)

    # Optimizer and scheduler
    optimiser = get_optimisers(model)
    scheduler = get_lr_schedulers(optimiser, args.num_steps)
    opts = make_list(optimiser)

    # Feature extraction hooks
    feature_layers = [2, 4]  # Adjust based on YOLOv8n architecture
    features = {idx: [] for idx in feature_layers}
    handles = []

    def hook_fn(layer_idx):
        def hook(module, input, output):
            features[layer_idx].append(output.detach())
        return hook

    for layer_idx in feature_layers:
        handle = model.model[layer_idx].register_forward_hook(hook_fn(layer_idx))
        handles.append(handle)

    # Training loop
    for i_iter in tqdm(range(args.num_steps)):
        for opt in opts:
            opt.zero_grad()
        FogPassFilter1_optimizer.zero_grad()
        FogPassFilter2_optimizer.zero_grad()

        for sub_i in range(args.iter_size):
            # Step 1: Train fog-pass filters

            model.eval()
            for param in model.parameters():
                param.requires_grad = False
            for param in FogPassFilter1.parameters():
                param.requires_grad = True
            for param in FogPassFilter2.parameters():
                param.requires_grad = True

            # Get batches
            batch_cwsf = next(cwsf_loader_iter, None)
            if batch_cwsf is None:
                cwsf_loader_iter = iter(cwsf_loader)
                batch_cwsf = next(cwsf_loader_iter)
            cw_img, sf_img, cw_label, sf_label, _, cw_domains, sf_domains= batch_cwsf
            cw_label = [{k: v.to(args.gpu) for k, v in label.items()} for label in cw_label]
            sf_label = [{k: v.to(args.gpu) for k, v in label.items()} for label in sf_label]

            sf_img, cw_img = (Variable(sf_img).to(args.gpu),
                            Variable(cw_img).to(args.gpu))

            # Map domains to IDs
            domain_map = {'CW': 0, 'SF': 1}
            all_domains = cw_domains + sf_domains

            # Forward passes
            for key in features:
                features[key].clear()
            _ = model(cw_img)
            _ = model(sf_img)

            features_cw = {idx: features[idx][0] for idx in feature_layers}
            features_sf = {idx: features[idx][1] for idx in feature_layers}

            fsm_weights = {'layer0': 0.5, 'layer1': 0.5}
            cw_features = {'layer0': features_cw[2], 'layer1': features_cw[4]}
            sf_features = {'layer0': features_sf[2], 'layer1': features_sf[4]}

            total_fpf_loss = 0

            for idx, layer in enumerate(fsm_weights):
                if idx == 0:
                    fogpassfilter = FogPassFilter1
                    fogpassfilter_optimizer = FogPassFilter1_optimizer
                elif idx == 1:
                    fogpassfilter = FogPassFilter2
                    fogpassfilter_optimizer = FogPassFilter2_optimizer

                fogpassfilter.train()
                fogpassfilter_optimizer.zero_grad()

                sf_gram = [0] * args.batch_size
                cw_gram = [0] * args.batch_size

                fog_factor_sf = [0] * args.batch_size
                fog_factor_cw = [0] * args.batch_size

                for batch_idx in range(args.batch_size):
                    sf_gram[batch_idx] = gram_matrix(sf_features[layer][batch_idx])
                    cw_gram[batch_idx] = gram_matrix(cw_features[layer][batch_idx])

                    vector_sf_gram = sf_gram[batch_idx][torch.triu(torch.ones_like(sf_gram[batch_idx])) == 1]
                    vector_cw_gram = cw_gram[batch_idx][torch.triu(torch.ones_like(cw_gram[batch_idx])) == 1]

                    fog_factor_sf[batch_idx] = fogpassfilter(vector_sf_gram)
                    fog_factor_cw[batch_idx] = fogpassfilter(vector_cw_gram)

                    # For plotting
                    # safe squeeze -> ensure shape (D,)
                    emb_sf = fog_factor_sf[batch_idx].detach().cpu().squeeze()
                    emb_cw = fog_factor_cw[batch_idx].detach().cpu().squeeze()
                    # choose layer key string consistent with your cw_features keys: 'layer0' or 'layer1'
                    layer_key = 'layer0' if idx == 0 else 'layer1'
                    all_factors[layer_key]['SF'].append(emb_sf.numpy())
                    all_factors[layer_key]['CW'].append(emb_cw.numpy())

                fog_factor_embeddings = torch.cat([torch.unsqueeze(f, 0) for tri in zip(fog_factor_sf, fog_factor_cw) for f in tri], 0)
                fog_factor_embeddings_norm = torch.norm(fog_factor_embeddings, p=2, dim=1).detach()
                fog_factor_embeddings = fog_factor_embeddings.div(fog_factor_embeddings_norm.unsqueeze(1))
                fog_factor_labels = torch.LongTensor([domain_map[d] for d in all_domains]).to(args.gpu)
                fog_pass_filter_loss = fogpassfilter_loss(fog_factor_embeddings, fog_factor_labels)
                total_fpf_loss += fog_pass_filter_loss

            total_fpf_loss.backward()

            for opt in opts:
                opt.step()
            FogPassFilter1_optimizer.step()
            FogPassFilter2_optimizer.step()
            scheduler.step()

    # Cleanup hooks
    for handle in handles:
        handle.remove()

    plot_cw_sf_layer(all_factors, layer_key='layer0', out_file='layer0.png')
    plot_cw_sf_layer(all_factors, layer_key='layer1', out_file='layer1.png')

if __name__ == '__main__':
    main()