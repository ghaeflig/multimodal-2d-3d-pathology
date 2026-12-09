import math

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

from hist3d.model.foundation_model import DinoV3


class DINOv3FeatureLoss(nn.Module):
    """
    Loss based on DINOv3 semantic features.

    THE MOST ROBUST option for extreme multimodal cases:
    - Pre-trained on diverse data (works across modalities)
    - Semantic understanding (not just intensity/edges)
    - Rotation-invariant representations
    - Robust to any affine transformation
    """

    def __init__(
        self,
        model_name="facebook/dinov3-vits16plus-pretrain-lvd1689m",
        resize_size_img1=1024,
        resize_size_img2=1024,
        num_register=4,
        layer="last",
        aggregation="mean",
        metric="cosine",
        device="cuda",
        auto_filter_method="variance",  # 'variance', 'norm', 'attention', or None
        auto_filter_top_k=0.3,  # Keep top 30% of patches
        apply_pca=False,  # NEW: apply PCA on patch features
        pca_components=64,  # NEW: number of PCA components to keep
        debug=False,  # Enable debug visualizations
    ):
        super(DINOv3FeatureLoss, self).__init__()

        self.num_register = num_register
        self.apply_pca = apply_pca
        self.pca_components = pca_components

        self.model = DinoV3(model_name)
        self.resize_size_img1 = resize_size_img1
        self.resize_size_img2 = resize_size_img2
        self.model = self.model.load()
        self.model.eval()

        self.model = self.model.to(device)

        # Freeze model
        for param in self.model.parameters():
            param.requires_grad = False

        self.layer = layer
        self.aggregation = aggregation
        self.metric = metric
        self.auto_filter_method = auto_filter_method
        self.auto_filter_top_k = auto_filter_top_k
        self.debug = debug

        # Store normalization parameters as buffers (for correct device handling)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(device))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(device))

    def _preprocess(self, img, resize_size):
        """
        Preprocess input image for DINOv3.

        Args:
            img: (batch, channels, H, W)

        Returns:
            preprocessed_img: (batch, channels, H', W')
        """
        if img.shape[1] == 1:
            img = img.repeat(1, 3, 1, 1)

        # Resize to expected input size
        img = F.interpolate(img, size=(resize_size, resize_size), mode="bilinear", align_corners=False, antialias=True)

        # Ensure [0, 1] range and float32
        if img.dtype != torch.float32:
            img = img.to(torch.float32)
        if img.max() > 1.0:
            img = img / 255.0

        # Normalize with ImageNet stats
        img = (img - self.mean) / self.std
        return img

    def get_attention_map(self, cache, img):
        q = cache["q"]  # (B, T, D)
        k = cache["k"]  # (B, T, D)

        B, T, D = q.shape
        num_heads = self.model.layer[-1].attention.num_heads
        head_dim = D // num_heads

        q = q.view(B, T, num_heads, head_dim).transpose(1, 2)  # (B, H, T, d)
        k = k.view(B, T, num_heads, head_dim).transpose(1, 2)

        attn = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(head_dim)
        attn = F.softmax(attn, dim=-1)  # (B, H, T, T)

        # CLS token attends to patches
        cls_to_patch = attn[:, :, 0, 1 + self.num_register :]  # (B, H, N)

        # Average over heads
        cls_to_patch = cls_to_patch.mean(dim=1)  # (B, N)

        B, N = cls_to_patch.shape
        h = w = int(N**0.5)
        assert h * w == N

        attn_map = cls_to_patch.view(B, h, w)

        attn_map = attn_map.unsqueeze(1)  # (B, 1, h, w)

        if self.debug:
            attn_map_plot = F.interpolate(attn_map, scale_factor=16, mode="bilinear", align_corners=False)

            attn_map_plot = attn_map_plot.squeeze(1)  # (B, H_img, W_img)

            attn_map_plot = attn_map_plot - attn_map_plot.min(dim=-1, keepdim=True)[0].min(dim=-2, keepdim=True)[0]
            attn_map_plot = attn_map_plot / (attn_map_plot.max(dim=-1, keepdim=True)[0].max(dim=-2, keepdim=True)[0] + 1e-8)
            img_np = img[0].cpu().numpy()  # Remove batch dimension
            img_np = (img_np - img_np.min()) / (img_np.max() - img_np.min())

            plt.figure(figsize=(10, 10))

            if img_np.shape[0] == 1:
                # Grayscale image
                plt.imshow(img_np[0], cmap="gray")
            else:
                # RGB image - transpose from (C, H, W) to (H, W, C)
                img_np = img_np.transpose(1, 2, 0)
                # Clip to [0, 1] range
                img_np = img_np.clip(0, 1)
                plt.imshow(img_np)

            plt.imshow(attn_map_plot[0].cpu(), cmap="jet", alpha=0.5)
            plt.axis("off")
            plt.show()

        return attn_map

    def _extract_features(self, img, resize_size, apply_mask, masked_img=None, threshold_mask=0.75, apply_auto_filter=False):
        """
        Extract DINOv3 features.

        Args:
            img: (batch, channels, H, W)

        Returns:
            features: (batch, feature_dim) or (batch, num_patches, feature_dim)
        """
        # Preprocess
        preprocessed_img = self._preprocess(img, resize_size=resize_size)

        cache = {}

        def q_hook(module, input, output):
            cache["q"] = output.detach()

        def k_hook(module, input, output):
            cache["k"] = output.detach()

        layer = self.model.layer[-1].attention

        hq = layer.q_proj.register_forward_hook(q_hook)
        hk = layer.k_proj.register_forward_hook(k_hook)

        # Extract features
        with torch.no_grad():
            outputs = self.model(preprocessed_img)

            if self.layer == "cls":
                # Use CLS token only (global representation without patches)
                features = outputs.last_hidden_state[:, 0, :]  # (batch, dim)
                hq.remove()
                hk.remove()
                features = F.normalize(features, p=2, dim=1)
                return features
            else:
                # For layer="last", "none", or other: extract patch features
                features = outputs.last_hidden_state

        hq.remove()
        hk.remove()

        attn_map = self.get_attention_map(cache, img=preprocessed_img)  # (B, h, w)

        # Remove CLS token for patch features
        patch_features = features[:, 1 + self.num_register :, :]  # (batch, num_patches, dim)

        # Calculate grid_size for debug visualization
        grid_size = resize_size // 16  # Standard DINOv3 patch size
        mask = None

        # Store original image for debug visualization
        original_img = img.clone() if self.debug else None

        if apply_mask:
            patch_features = patch_features[0]  # Remove batch dimension
            # Raw img if not masked_img is provided otherwise with the normalization the outside is not 0 anymore.
            mask = self.create_background_mask(img if masked_img is None else masked_img, resize_size, threshold=threshold_mask)
            patch_features = self.filter_tokens(patch_features, mask)
            patch_features = patch_features.unsqueeze(0)  # (1, num_patches, dim)

        if apply_auto_filter:
            # NEW: Automatic filtering without manual mask
            patch_features = patch_features[0]  # Remove batch dimension
            patch_features = self.auto_filter_patches(
                patch_features,
                method=self.auto_filter_method,
                top_k=self.auto_filter_top_k,
                mask=mask,  # Pass the mask for debug visualization
                grid_size=grid_size,  # Pass grid size for debug visualization
                original_img=original_img,  # Pass original image for visualization
                attn_map=attn_map,  # Pass attention map for attention-based filtering
            )
            patch_features = patch_features.unsqueeze(0)

        # Aggregate patch features
        if self.aggregation == "mean":
            features = patch_features.mean(dim=1)  # (batch, dim)
        elif self.aggregation == "max":
            features = patch_features.max(dim=1)[0]  # (batch, dim)
        elif self.aggregation == "none":
            features = patch_features  # Keep all patches

        # Normalize AFTER aggregation (along feature dimension)
        if self.aggregation == "none":
            # For patch-level: normalize each patch's feature vector
            features = F.normalize(features, p=2, dim=2)  # (batch, num_patches, feature_dim)
        else:
            # For global: normalize the aggregated feature vector
            features = F.normalize(features, p=2, dim=1)  # (batch, feature_dim)

        return features

    def sinkhorn_uniform(self, cost: torch.Tensor, reg: float = 0.05, n_iters: int = 50) -> torch.Tensor:
        """Sinkhorn algorithm for optimal transport with uniform distributions.

        Args:
            cost: (N, M) squared distance matrix
            reg: Regularization parameter
            n_iters: Number of Sinkhorn iterations

        Returns:
            Transport matrix P of shape (N, M)
        """
        N, M = cost.shape
        K = torch.exp(-cost / reg)
        a = torch.full((N,), 1.0 / N, device=cost.device)
        b = torch.full((M,), 1.0 / M, device=cost.device)

        u = torch.ones_like(a)
        v = torch.ones_like(b)

        for _ in range(n_iters):
            u = a / (K @ v + 1e-8)  # Add small epsilon for numerical stability
            v = b / (K.t() @ u + 1e-8)

        return torch.diag(u) @ K @ torch.diag(v)

    def wasserstein_procrustes_distance(
        self,
        X: torch.Tensor,
        Y: torch.Tensor,
        reg: float = 0.05,
        ot_iters: int = 40,
        alt_iters: int = 6,
    ) -> float:
        """Compute Wasserstein-Procrustes distance between two sets of tokens.

        Args:
            X: (N, D) CT slice tokens
            Y: (M, D) H&E tokens
            reg: Sinkhorn regularization
            ot_iters: Sinkhorn iterations
            alt_iters: Alternating optimization iterations

        Returns:
            Scalar distance value
        """
        N, D = X.shape
        Q = torch.eye(D, device=X.device)

        for _ in range(alt_iters):
            # Rotate X
            XQ = X @ Q

            # Cost matrix (squared Euclidean distances)
            x2 = (XQ**2).sum(dim=1, keepdim=True)
            y2 = (Y**2).sum(dim=1, keepdim=True).T
            C = x2 + y2 - 2 * (XQ @ Y.T)

            # Optimal transport
            P = self.sinkhorn_uniform(C, reg=reg, n_iters=ot_iters)

            # Procrustes update
            Mmat = X.T @ P @ Y
            U, _, Vt = torch.linalg.svd(Mmat, full_matrices=False)
            Q = U @ Vt

        # Final transport cost
        XQ = X @ Q
        x2 = (XQ**2).sum(dim=1, keepdim=True)
        y2 = (Y**2).sum(dim=1, keepdim=True).T
        C = x2 + y2 - 2 * (XQ @ Y.T)

        distance = (P * C).sum()

        return distance

    def create_background_mask(self, ct_slice: torch.Tensor, resize_size: int, threshold: float = 0.75) -> torch.Tensor:
        """Create a binary background mask from a CT slice tensor.

        Args:
            ct_slice: (H, W) or (1, H, W) or (batch, 1, H, W) tensor
            threshold: Threshold for binary mask (default 0.01)
            visualize: Whether to show the mask

        Returns:
            Binary mask tensor of shape (grid_size, grid_size)
        """
        # Handle different input shapes
        if ct_slice.ndim == 4:  # (batch, channels, H, W)
            ct_slice = ct_slice[0, 0]  # Take first batch and channel
        elif ct_slice.ndim == 3:  # (channels, H, W)
            ct_slice = ct_slice[0]  # Take first channel
        elif ct_slice.ndim == 2:  # (H, W)
            pass  # Already correct shape
        else:
            raise ValueError(f"Unexpected ct_slice shape: {ct_slice.shape}")

        # Create binary mask (non-zero pixels are foreground)
        mask = (ct_slice > 0).float()  # (H, W)

        # Add batch and channel dimensions for interpolation
        mask = mask.unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)

        # Calculate grid_size from patch features
        # Assuming DINOv3 with patch_size=16 and resize_size=1024
        grid_size = resize_size // 16  # Standard DINOv3 patch size

        # Resize to grid size using bilinear interpolation
        mask_grid = F.interpolate(mask, size=(grid_size, grid_size), mode="bilinear", align_corners=False)  # (1, 1, grid_size, grid_size)

        # Remove batch and channel dimensions
        mask_grid = mask_grid.squeeze(0).squeeze(0)  # (grid_size, grid_size)

        # Apply threshold after resize (to handle interpolation artifacts)
        mask_grid = mask_grid >= threshold  # Boolean tensor

        # Store for later use
        self.background_mask = mask_grid
        self.grid_size = grid_size

        # valid_tokens = mask_grid.sum().item()
        # total_tokens = mask_grid.numel()
        # print(f"Created background mask: {valid_tokens}/{total_tokens} valid tokens ({100*valid_tokens/total_tokens:.1f}%)")

        return mask_grid

    def filter_tokens(self, features: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Filter feature tokens using a binary mask.

        Args:
            features: (N, D) tensor or (H, W, D) grid of tokens
            mask: (H, W) binary mask where True/1 = keep, False/0 = discard

        Returns:
            filtered_tokens: (M, D) where M = number of True values in mask
        """
        # If features are flat (N, D), reshape to grid
        if features.ndim == 2:
            # Assume square grid
            grid_h = grid_w = int(torch.sqrt(torch.tensor(features.shape[0], dtype=torch.float32)).item())
            feature_dim = features.shape[1]
            features = features.reshape(grid_h, grid_w, feature_dim)

        # Ensure mask is boolean
        if mask.dtype != torch.bool:
            mask = mask.bool()

        # Apply mask and keep only valid tokens
        filtered_tokens = features[mask]  # Shape: (M, feature_dim)

        return filtered_tokens

    def filter_patches_by_variance(
        self, features: torch.Tensor, top_k: float = 0.5, mask=None, grid_size=None, original_img=None
    ) -> torch.Tensor:
        """Filter patches by feature variance (high variance = more information).

        Args:
            features: (N, D) patch features
            top_k: Fraction of patches to keep (0.5 = top 50%)
            mask: Optional mask used before this filtering
            grid_size: Grid size for debug visualization
            original_img: Original image for visualization

        Returns:
            filtered_features: (M, D) where M = int(N * top_k)
        """
        # Compute variance of each patch's feature vector
        variance = features.var(dim=1)  # (N,)

        # Keep top-k patches with highest variance
        num_keep = max(1, int(features.shape[0] * top_k))
        top_indices = torch.topk(variance, num_keep, largest=True).indices

        # Debug visualization
        if self.debug and grid_size is not None:
            self._plot_metric_map(
                variance,
                grid_size,
                mask=mask,
                title=f"Variance Map (top_k={top_k})",
                # save_path=f"debug_variance_map.png",
                original_img=original_img,
                selected_indices=top_indices,
            )

        return features[top_indices]

    def filter_patches_by_norm(
        self, features: torch.Tensor, top_k: float = 0.5, mask=None, grid_size=None, original_img=None
    ) -> torch.Tensor:
        """Filter patches by L2 norm (high norm = more activation/information).

        Args:
            features: (N, D) patch features
            top_k: Fraction of patches to keep
            mask: Optional mask used before this filtering
            grid_size: Grid size for debug visualization
            original_img: Original image for visualization

        Returns:
            filtered_features: (M, D) where M = int(N * top_k)
        """
        # Compute L2 norm of each patch
        norms = torch.norm(features, p=2, dim=1)  # (N,)

        # Keep top-k patches with highest norm
        num_keep = max(1, int(features.shape[0] * top_k))
        top_indices = torch.topk(norms, num_keep, largest=True).indices

        # Debug visualization
        if self.debug and grid_size is not None:
            self._plot_metric_map(
                norms,
                grid_size,
                mask=mask,
                title=f"L2 Norm Map (top_k={top_k})",
                # save_path=f"debug_norm_map.png",
                original_img=original_img,
                selected_indices=top_indices,
            )

        return features[top_indices]

    def filter_patches_by_attention(
        self, features: torch.Tensor, attn_map: torch.Tensor, top_k: float = 0.5, mask=None, grid_size=None, original_img=None
    ) -> torch.Tensor:
        """Filter patches using model's attention scores.

        Args:
            features: (N, D) patch features
            attn_map: (1, h, w) attention map from get_attention_map
            top_k: Fraction of patches to keep
            mask: Optional mask used before this filtering
            grid_size: Grid size for debug visualization
            original_img: Original image for visualization

        Returns:
            filtered_features: (M, D) where M = int(N * top_k)
        """
        # Extract attention weights from map
        # attn_map is (B, 1, h, w), squeeze to get (h, w)
        attn_grid = attn_map.squeeze()  # (h, w)

        # If mask was applied before, we need to extract only the masked attention values
        if mask is not None:
            # Apply mask to get only valid attention weights
            attn_weights = attn_grid[mask]  # (N,) where N = number of True in mask
        else:
            # No mask: flatten the grid
            attn_weights = attn_grid.flatten()  # (h*w,)

        num_keep = max(1, int(features.shape[0] * top_k))
        top_indices = torch.topk(attn_weights, num_keep, largest=True).indices

        # Debug visualization
        if self.debug and grid_size is not None:
            self._plot_metric_map(
                attn_weights,
                grid_size,
                mask=mask,
                title=f"Attention Map (top_k={top_k})",
                original_img=original_img,
                selected_indices=top_indices,
            )

        return features[top_indices]

    def filter_patches_by_entropy(
        self, features: torch.Tensor, top_k: float = 0.5, bins: int = 50, mask=None, grid_size=None, original_img=None
    ) -> torch.Tensor:
        """Filter patches by Shannon entropy (high entropy = more information/diversity).

        Args:
            features: (N, D) patch features
            top_k: Fraction of patches to keep (0.5 = top 50%)
            bins: Number of bins for histogram-based entropy estimation
            mask: Optional mask used before this filtering
            grid_size: Grid size for debug visualization
            original_img: Original image for visualization

        Returns:
            filtered_features: (M, D) where M = int(N * top_k)
        """
        N, D = features.shape
        entropies = torch.zeros(N, device=features.device)

        for i in range(N):
            patch_features = features[i]  # (D,)

            # Normalize to [0, 1] for histogram
            patch_min = patch_features.min()
            patch_max = patch_features.max()
            if patch_max > patch_min:
                normalized = (patch_features - patch_min) / (patch_max - patch_min)
            else:
                # Constant patch (no information)
                entropies[i] = 0.0
                continue

            # Compute histogram
            hist = torch.histc(normalized, bins=bins, min=0.0, max=1.0)

            # Normalize histogram to get probability distribution
            hist = hist / hist.sum()

            # Remove zero bins (log(0) is undefined)
            hist = hist[hist > 0]

            # Shannon entropy: H = -sum(p * log(p))
            entropy = -torch.sum(hist * torch.log(hist))
            entropies[i] = entropy

        # Keep top-k patches with highest entropy
        num_keep = max(1, int(N * top_k))
        top_indices = torch.topk(entropies, num_keep, largest=True).indices

        # Debug visualization
        if self.debug and grid_size is not None:
            self._plot_metric_map(
                entropies,
                grid_size,
                mask=mask,
                title=f"Entropy Map (top_k={top_k})",
                # save_path=f"debug_entropy_map.png",
                original_img=original_img,
                selected_indices=top_indices,
            )

        return features[top_indices]

    def auto_filter_patches(
        self, features: torch.Tensor, method: str, top_k: float, mask=None, grid_size=None, original_img=None, attn_map=None
    ) -> torch.Tensor:
        """Automatically filter patches based on information content.

        Args:
            features: (N, D) patch features
            method: 'variance', 'norm', 'entropy', or 'attention'
            top_k: Fraction of patches to keep (0.0-1.0)
            mask: Optional mask that was applied before this filtering
            grid_size: Grid size for debug visualization
            original_img: Original image for visualization
            attn_map: Attention map from get_attention_map for attention-based filtering

        Returns:
            filtered_features: (M, D) where M <= N
        """
        if method == "variance":
            return self.filter_patches_by_variance(features, top_k, mask=mask, grid_size=grid_size, original_img=original_img)
        elif method == "norm":
            return self.filter_patches_by_norm(features, top_k, mask=mask, grid_size=grid_size, original_img=original_img)
        elif method == "entropy":
            return self.filter_patches_by_entropy(features, top_k, mask=mask, grid_size=grid_size, original_img=original_img)
        elif method == "attention":
            if attn_map is None:
                raise ValueError("Attention map required for attention-based filtering")
            return self.filter_patches_by_attention(features, attn_map, top_k, mask=mask, grid_size=grid_size, original_img=original_img)
        else:
            raise ValueError(f"Unknown auto_filter_method: {method}")

    def _plot_metric_map(
        self, metric_values, grid_size, mask=None, title="Metric Map", save_path=None, original_img=None, selected_indices=None
    ):
        """Plot 2D heatmap of metric values alongside the original image and selection mask.

        Args:
            metric_values: (N,) tensor of metric values for N patches
            grid_size: Size of the grid (assumes square grid)
            mask: Optional (grid_size, grid_size) boolean mask. If provided, metric_values
                  correspond only to masked (valid) patches
            title: Plot title
            save_path: Optional path to save the plot
            original_img: Optional (batch, channels, H, W) original image for reference
            selected_indices: Optional (M,) indices of selected patches after top-k filtering
        """
        # Create full grid
        metric_grid = torch.full((grid_size, grid_size), float("nan"), device=metric_values.device)

        if mask is not None:
            # Fill only the masked (valid) positions
            metric_grid[mask] = metric_values
        else:
            # No mask: reshape directly
            metric_grid = metric_values.reshape(grid_size, grid_size)

        # Convert to numpy for plotting
        metric_grid_np = metric_grid.cpu().numpy()

        # Create selection mask if indices provided
        selection_mask_np = None
        if selected_indices is not None:
            selection_mask = torch.zeros(metric_values.shape[0], dtype=torch.bool, device=metric_values.device)
            selection_mask[selected_indices] = True

            # Create full grid for selection mask
            selection_grid = torch.zeros((grid_size, grid_size), dtype=torch.float32, device=metric_values.device)
            if mask is not None:
                # Fill only the masked positions with selection info
                selection_grid[mask] = selection_mask.float()
            else:
                selection_grid = selection_mask.float().reshape(grid_size, grid_size)

            selection_mask_np = selection_grid.cpu().numpy()

        # Create figure with subplots
        num_plots = 2 if original_img is not None else 1
        if selected_indices is not None:
            num_plots += 1

        fig, axes = plt.subplots(1, num_plots, figsize=(8 * num_plots, 8))
        if num_plots == 1:
            axes = [axes]

        ax_idx = 0

        # Plot original image if provided
        if original_img is not None:
            img_np = original_img[0].cpu().numpy()  # Remove batch dimension
            if img_np.shape[0] == 1:
                # Grayscale image
                axes[ax_idx].imshow(img_np[0], cmap="gray")
            else:
                # RGB image - transpose from (C, H, W) to (H, W, C)
                img_np = img_np.transpose(1, 2, 0)
                # Clip to [0, 1] range
                img_np = img_np.clip(0, 1)
                axes[ax_idx].imshow(img_np)

            axes[ax_idx].set_title("Original Image")
            axes[ax_idx].set_xlabel("X")
            axes[ax_idx].set_ylabel("Y")
            axes[ax_idx].axis("on")
            ax_idx += 1

        # Plot metric map
        im = axes[ax_idx].imshow(metric_grid_np, cmap="viridis", interpolation="nearest")
        plt.colorbar(im, ax=axes[ax_idx], label="Metric Value")
        axes[ax_idx].set_title(title)
        axes[ax_idx].set_xlabel("Patch X")
        axes[ax_idx].set_ylabel("Patch Y")
        ax_idx += 1

        # Plot selection mask if available
        if selection_mask_np is not None:
            im_mask = axes[ax_idx].imshow(selection_mask_np, cmap="RdYlGn", interpolation="nearest", vmin=0, vmax=1)
            plt.colorbar(im_mask, ax=axes[ax_idx], label="Selected", ticks=[0, 1])
            axes[ax_idx].set_title(f"Selected Patches ({selected_indices.shape[0]} patches)")
            axes[ax_idx].set_xlabel("Patch X")
            axes[ax_idx].set_ylabel("Patch Y")

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            print(f"Saved metric map to {save_path}")
        else:
            plt.show()

        plt.close(fig)

    def forward(
        self,
        img1,
        img2,
        feat1=None,
        feat2=None,
        apply_mask1=False,
        apply_mask2=False,
        masked_img1=None,
        masked_img2=None,
        threshold_mask1=0.75,
        threshold_mask2=0.75,
        apply_auto_filter1=False,
        apply_auto_filter2=False,
    ):
        """
        Compute cosine distance between DINOv3 features.

        Args:
            img1: Fixed image (H&E)
            img2: Moving image (CT slice)

        Returns:
            loss: Feature distance (lower = more similar)
        """
        # Extract features
        if feat1 is None:
            feat1 = self._extract_features(
                img1,
                self.resize_size_img1,
                apply_mask=apply_mask1,
                masked_img=masked_img1,
                threshold_mask=threshold_mask1,
                apply_auto_filter=apply_auto_filter1,
            )  # (batch, dim) or (batch, N, dim)
        if feat2 is None:
            feat2 = self._extract_features(
                img2,
                self.resize_size_img2,
                apply_mask=apply_mask2,
                masked_img=masked_img2,
                threshold_mask=threshold_mask2,
                apply_auto_filter=apply_auto_filter2,
            )  # (batch, dim) or (batch, N, dim)

        if self.aggregation == "none":
            # Patch-level comparison
            # Use optimal transport or nearest neighbor matching
            batch_size = feat1.shape[0]
            losses = []

            for b in range(batch_size):
                f1 = feat1[b]  # (N1, D)
                f2 = feat2[b]  # (N2, D)

                # Apply joint PCA before metric computation
                if self.apply_pca:
                    f1, f2 = self._apply_pca(f1, f2)

                if self.metric == "wasserstein_procrustes":
                    distance = self.wasserstein_procrustes_distance(f1, f2)
                    losses.append(distance)
                elif self.metric == "sinkhorn":
                    # Best for misaligned same-slide images: OT on patch distributions
                    loss = self.sinkhorn_loss(f1, f2)
                    losses.append(loss)
                elif self.metric == "histogram":
                    # Fully order-invariant: compare feature marginal distributions
                    loss = self.histogram_intersection_loss(f1, f2)
                    losses.append(loss)
                else:
                    # Bidirectional nearest-neighbor cosine (existing)
                    sim_matrix = torch.mm(f1, f2.t())
                    max_sim_1to2 = sim_matrix.max(dim=1)[0].mean()
                    max_sim_2to1 = sim_matrix.max(dim=0)[0].mean()
                    loss = 1.0 - (max_sim_1to2 + max_sim_2to1) / 2
                    losses.append(loss)

            return torch.stack(losses).mean(), feat1, feat2
        else:
            if self.metric == "cosine":
                # Global feature comparison
                # Cosine distance
                cos_sim = (feat1 * feat2).sum(dim=1).mean()

                # Convert to loss (0 = identical, 2 = opposite)
                loss = 1.0 - cos_sim
            elif self.metric == "l2":
                # L2 distance
                loss = F.mse_loss(feat1, feat2)
            else:
                raise ValueError(f"Unknown metric: {self.metric}")
            return loss, feat1, feat2

    def _apply_pca(self, features1: torch.Tensor, features2: torch.Tensor):
        """Apply joint PCA on two sets of patch features to reduce dimensionality.

        Fits PCA on the concatenation of both feature sets so the projection
        is shared — critical for cross-modal comparison.

        Args:
            features1: (N1, D) patch features from image 1
            features2: (N2, D) patch features from image 2

        Returns:
            features1_pca: (N1, K) projected features
            features2_pca: (N2, K) projected features
        """
        k = min(self.pca_components, features1.shape[1], features1.shape[0], features2.shape[0])
        print(f"Applying PCA: reducing from {features1.shape[1]} to {k} dimensions")

        # Concatenate for joint PCA basis
        combined = torch.cat([features1, features2], dim=0)  # (N1+N2, D)

        # Center
        mean = combined.mean(dim=0, keepdim=True)
        combined_centered = combined - mean
        features1_centered = features1 - mean
        features2_centered = features2 - mean

        # PCA via SVD (torch.pca_lowrank is memory-efficient)
        _, _, V = torch.pca_lowrank(combined_centered, q=k, center=False)  # V: (D, k)

        features1_pca = features1_centered @ V  # (N1, k)
        features2_pca = features2_centered @ V  # (N2, k)

        # Re-normalize after projection
        features1_pca = F.normalize(features1_pca, p=2, dim=1)
        features2_pca = F.normalize(features2_pca, p=2, dim=1)

        return features1_pca, features2_pca

    def histogram_intersection_loss(self, features1: torch.Tensor, features2: torch.Tensor, bins: int = 64) -> torch.Tensor:
        """Alignment-invariant loss using per-dimension feature histograms.

        Each feature dimension is treated independently. The histogram
        intersection measures overlap between the two patch distributions.
        This is completely invariant to patch ordering (spatial layout).

        Args:
            features1: (N1, D) normalized patch features
            features2: (N2, D) normalized patch features
            bins: number of histogram bins per dimension

        Returns:
            Scalar loss in [0, 1] (0 = identical distributions)
        """
        D = features1.shape[1]
        intersections = []

        # Use joint min/max per dimension for comparable bins
        combined = torch.cat([features1, features2], dim=0)
        f_min = combined.min(dim=0).values  # (D,)
        f_max = combined.max(dim=0).values  # (D,)

        for d in range(D):
            lo = f_min[d].item()
            hi = f_max[d].item()
            if hi <= lo:
                continue

            h1 = torch.histc(features1[:, d], bins=bins, min=lo, max=hi)
            h2 = torch.histc(features2[:, d], bins=bins, min=lo, max=hi)

            h1 = h1 / (h1.sum() + 1e-8)
            h2 = h2 / (h2.sum() + 1e-8)

            intersections.append(torch.minimum(h1, h2).sum())

        if not intersections:
            return torch.tensor(1.0, device=features1.device)

        mean_intersection = torch.stack(intersections).mean()
        return 1.0 - mean_intersection

    def sinkhorn_loss(self, features1: torch.Tensor, features2: torch.Tensor, reg: float = 0.05, n_iters: int = 50) -> torch.Tensor:
        """Compute Sinkhorn OT loss between two patch feature distributions.

        Alignment-invariant: matches patches by feature similarity,
        not spatial position.

        Args:
            features1: (N1, D) normalized patch features
            features2: (N2, D) normalized patch features
            reg: Sinkhorn regularization (larger = smoother/faster)
            n_iters: Sinkhorn iterations

        Returns:
            Scalar OT loss
        """
        # Cosine distance matrix (features are L2-normalized)
        # cos_sim in [-1,1], cost = 1 - cos_sim in [0,2]
        cost = 1.0 - features1 @ features2.T  # (N1, N2)

        P = self.sinkhorn_uniform(cost, reg=reg, n_iters=n_iters)
        loss = (P * cost).sum()
        return loss
