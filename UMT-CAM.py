import torch
import torch.nn.functional as F
import numpy as np
from typing import Dict, Tuple, Optional


class UMTCAMGenerator:

    def __init__(
            self,
            alpha: float = 1.0,
            beta: float = 1.0,
            gamma: float = 0.5,
            num_contrast_classes: int = 3,
            comp_temperature: float = 1.0,
            consistency_threshold: float = 0.3,
            confidence_scale: float = 1.0,
            use_component_uncertainty: bool = True,
            use_spatial_consistency: bool = True,
            use_classification_confidence: bool = True,
    ):
        self.alpha = alpha
        self.beta_base = beta
        self.gamma_base = gamma
        self.num_contrast_classes = num_contrast_classes
        self.comp_temperature = comp_temperature
        self.consistency_threshold = consistency_threshold
        self.confidence_scale = confidence_scale
        self.lambda_neg_diff = 0.5
        self.use_component_uncertainty = use_component_uncertainty
        self.use_spatial_consistency = use_spatial_consistency
        self.use_classification_confidence = use_classification_confidence

    def generate(
            self,
            feature_maps: torch.Tensor,
            fc_weights: torch.Tensor,
            target_class: torch.Tensor,
            logits: torch.Tensor,
            return_components: bool = False,
    ) -> Dict[str, np.ndarray]:
        M_gain, M_diff, M_inhib = self._compute_base_components(
            feature_maps, fc_weights, target_class, logits
        )
        M_gain = self._normalize(M_gain)
        M_diff = self._normalize(F.relu(M_diff))
        M_inhib = self._normalize(F.relu(M_inhib))

        U_diff = self._component_uncertainty_activation(M_diff)
        U_inhib = self._component_uncertainty_entropy(M_inhib)

        C_gain_diff = self._spatial_consistency_jaccard(M_gain, M_diff)
        C_gain_inhib = self._spatial_consistency_diff(M_gain, M_inhib)

        confidence = self._compute_classification_confidence(logits, target_class)

        beta_map, gamma_map = self._compute_dynamic_weights(
            U_diff, U_inhib, C_gain_diff, C_gain_inhib, confidence
        )

        cam = self.alpha * M_gain + beta_map * M_diff * (1 - M_gain) - gamma_map * M_inhib * (1 - M_gain)
        cam = F.relu(cam)
        cam = self._normalize(cam)

        result = {
            'cam': cam.detach().cpu().numpy().astype(np.float32)
        }

        if return_components:
            result['M_gain'] = self._normalize(M_gain).detach().cpu().numpy()
            result['M_diff'] = self._normalize(F.relu(M_diff)).detach().cpu().numpy()
            result['M_inhib'] = self._normalize(F.relu(M_inhib)).detach().cpu().numpy()
            result['U_diff'] = U_diff.detach().cpu().numpy()
            result['U_inhib'] = U_inhib.detach().cpu().numpy()
            result['consistency_map'] = C_gain_diff.detach().cpu().numpy()
            result['beta_map'] = beta_map.detach().cpu().numpy()
            result['gamma_map'] = gamma_map.detach().cpu().numpy()
            result['confidence'] = confidence.detach().cpu().numpy()

        return result

    def _compute_base_components(
            self,
            feature_maps: torch.Tensor,
            fc_weights: torch.Tensor,
            target_class: torch.Tensor,
            logits: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, C = feature_maps.shape[:2]
        device = feature_maps.device
        num_classes = fc_weights.shape[0]

        w_target_fc = fc_weights[target_class]
        w_positive = F.relu(w_target_fc)
        M_gain = (w_positive.unsqueeze(-1).unsqueeze(-1) * feature_maps).sum(dim=1)

        w_negative = F.relu(-w_target_fc)
        M_inhib = (w_negative.unsqueeze(-1).unsqueeze(-1) * feature_maps).sum(dim=1)

        logits_masked = logits.clone()
        for b in range(B):
            logits_masked[b, target_class[b]] = float('-inf')

        k = min(self.num_contrast_classes, num_classes - 1)
        _, contrast_indices = logits_masked.topk(k, dim=1)

        w_target_grad = self._compute_gradient_weights(feature_maps, fc_weights, target_class)

        topk_logits = logits_masked.gather(1, contrast_indices)
        contrast_softmax_weights = F.softmax(topk_logits, dim=1)

        w_contrast_grad = torch.zeros(B, C, device=device)
        for i in range(k):
            class_idx = contrast_indices[:, i]
            grad_i = self._compute_gradient_weights(feature_maps, fc_weights, class_idx)
            w_contrast_grad += contrast_softmax_weights[:, i].unsqueeze(1) * grad_i

        w_target_norm = self._normalize_weights(F.relu(w_target_grad))
        w_contrast_norm = self._normalize_weights(F.relu(w_contrast_grad))

        w_diff_grad = w_target_norm - w_contrast_norm

        w_diff_positive = F.relu(w_diff_grad)
        M_diff = (w_diff_positive.unsqueeze(-1).unsqueeze(-1) * feature_maps).sum(dim=1)

        w_diff_negative = F.relu(-w_diff_grad)
        M_inhib_from_diff = (w_diff_negative.unsqueeze(-1).unsqueeze(-1) * feature_maps).sum(dim=1)
        M_inhib = M_inhib + self.lambda_neg_diff * M_inhib_from_diff

        return M_gain, M_diff, M_inhib

    def _normalize_weights(self, w: torch.Tensor) -> torch.Tensor:
        w_min = w.min(dim=1, keepdim=True)[0]
        w_max = w.max(dim=1, keepdim=True)[0]
        return (w - w_min) / (w_max - w_min + 1e-7)

    def _compute_gradient_weights(
            self,
            feature_maps: torch.Tensor,
            fc_weights: torch.Tensor,
            class_indices: torch.Tensor,
    ) -> torch.Tensor:
        B = feature_maps.shape[0]
        device = feature_maps.device

        with torch.enable_grad():
            feat = feature_maps.detach().clone()
            feat.requires_grad = True
            fc_w = fc_weights.detach()
            gap = feat.mean(dim=(2, 3))
            logits_recomputed = torch.matmul(gap, fc_w.t())
            scores = logits_recomputed[torch.arange(B, device=device), class_indices]
            grads = torch.autograd.grad(
                outputs=scores.sum(),
                inputs=feat,
                create_graph=False,
                retain_graph=False,
            )[0]

        return grads.mean(dim=(2, 3))

    def _component_uncertainty_activation(self, component: torch.Tensor) -> torch.Tensor:
        comp_norm = self._normalize(F.relu(component))
        return (1 - comp_norm).clamp(0, 1)

    def _component_uncertainty_entropy(self, component: torch.Tensor) -> torch.Tensor:
        kernel_size = 3
        padding = kernel_size // 2
        comp_4d = F.relu(component).unsqueeze(1)

        local_sum = F.avg_pool2d(comp_4d, kernel_size, stride=1, padding=padding) * (kernel_size ** 2)
        local_sum = local_sum.clamp(min=1e-7)
        local_prob = comp_4d / local_sum

        local_entropy = F.avg_pool2d(
            -local_prob * torch.log(local_prob + 1e-7),
            kernel_size, stride=1, padding=padding,
        ) * (kernel_size ** 2)

        max_entropy = np.log(kernel_size ** 2)
        return (local_entropy / max_entropy).squeeze(1).clamp(0, 1)

    def _spatial_consistency_jaccard(self, map1: torch.Tensor, map2: torch.Tensor) -> torch.Tensor:
        map1_norm = self._normalize(F.relu(map1))
        map2_norm = self._normalize(F.relu(map2))
        numerator = 2 * map1_norm * map2_norm
        denominator = map1_norm ** 2 + map2_norm ** 2 + 1e-7
        return (numerator / denominator).clamp(0, 1)

    def _spatial_consistency_diff(self, map1: torch.Tensor, map2: torch.Tensor) -> torch.Tensor:
        map1_norm = self._normalize(F.relu(map1))
        map2_norm = self._normalize(F.relu(map2))
        diff = torch.abs(map1_norm - map2_norm)
        return (1 - diff).clamp(0, 1)

    def _compute_classification_confidence(
            self,
            logits: torch.Tensor,
            target_class: torch.Tensor,
    ) -> torch.Tensor:
        B = logits.shape[0]
        probs = F.softmax(logits, dim=1)
        return probs[torch.arange(B, device=logits.device), target_class]

    def _compute_dynamic_weights(
            self,
            U_diff: torch.Tensor,
            U_inhib: torch.Tensor,
            C_gain_diff: torch.Tensor,
            C_gain_inhib: torch.Tensor,
            confidence: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, H, W = U_diff.shape
        device = U_diff.device

        beta_map = torch.ones(B, H, W, device=device) * self.beta_base
        gamma_map = torch.ones(B, H, W, device=device) * self.gamma_base

        if self.use_component_uncertainty:
            beta_map = beta_map * (1 - U_diff) ** self.comp_temperature

        if self.use_spatial_consistency:
            consistency_gate = torch.sigmoid((C_gain_diff - self.consistency_threshold) * 10)
            beta_map = beta_map * consistency_gate

        if self.use_classification_confidence:
            beta_map = beta_map * (confidence.view(B, 1, 1) * self.confidence_scale)

        if self.use_component_uncertainty:
            gamma_map = gamma_map * (1 - U_inhib) ** self.comp_temperature

        if self.use_spatial_consistency:
            gamma_map = gamma_map * (1 - C_gain_inhib)

        return beta_map, gamma_map

    def _normalize(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        x_flat = x.view(B, -1)
        x_min = x_flat.min(dim=1, keepdim=True)[0]
        x_max = x_flat.max(dim=1, keepdim=True)[0]
        return ((x_flat - x_min) / (x_max - x_min + 1e-7)).view_as(x)


class UMTCAMRegionWise:

    def __init__(
            self,
            alpha: float = 1.0,
            beta: float = 1.0,
            gamma: float = 0.5,
            num_contrast_classes: int = 3,
            comp_temperature: float = 1.0,
            consistency_threshold: float = 0.3,
            region_grid: int = 4,
            prior_weights: list = None,
            temperature: float = 1.0,
            use_channel_variance: bool = True,
            use_cross_layer_filter: bool = True,
            use_edge_aware: bool = True,
            cross_layer_threshold: float = 0.1,
            edge_boost_factor: float = 1.5,
    ):
        self.umt_cam = UMTCAMGenerator(
            alpha=alpha,
            beta=beta,
            gamma=gamma,
            num_contrast_classes=num_contrast_classes,
            comp_temperature=comp_temperature,
            consistency_threshold=consistency_threshold,
        )

        self.region_grid = region_grid
        self.prior_weights = prior_weights or [0.2, 0.2, 0.3, 1.0]
        self.temperature = temperature
        self.use_channel_variance = use_channel_variance
        self.use_cross_layer_filter = use_cross_layer_filter
        self.use_edge_aware = use_edge_aware
        self.cross_layer_threshold = cross_layer_threshold
        self.edge_boost_factor = edge_boost_factor

    def generate(
            self,
            multi_features: Dict[str, torch.Tensor],
            fc_weights: torch.Tensor,
            target_class: torch.Tensor,
            logits: torch.Tensor,
            return_components: bool = False,
    ) -> Dict[str, np.ndarray]:
        device = target_class.device
        layer4_feat = multi_features['layer4']
        target_h, target_w = layer4_feat.shape[2:]
        G = self.region_grid

        umt_cam_result = self.umt_cam.generate(
            feature_maps=layer4_feat,
            fc_weights=fc_weights,
            target_class=target_class,
            logits=logits,
            return_components=return_components,
        )
        cam_layer4 = torch.from_numpy(umt_cam_result['cam']).to(device)

        layer_cams = {'layer4': cam_layer4}
        region_confidences = {}

        layer4_attention = F.adaptive_avg_pool2d(cam_layer4.unsqueeze(1), (G, G)).squeeze(1)

        for name in ['layer1', 'layer2', 'layer3']:
            if name not in multi_features:
                continue

            feat = multi_features[name]
            H, W = feat.shape[2:]

            attention = F.interpolate(
                cam_layer4.unsqueeze(1), size=(H, W),
                mode='bilinear', align_corners=False,
            ).squeeze(1)

            weighted_feat = feat * attention.unsqueeze(1)
            channel_weights = F.softmax(feat.mean(dim=(2, 3)), dim=1)
            cam = (channel_weights.unsqueeze(-1).unsqueeze(-1) * weighted_feat).sum(dim=1)
            cam = F.relu(cam)

            cam_up = F.interpolate(
                cam.unsqueeze(1), size=(target_h, target_w),
                mode='bilinear', align_corners=False,
            ).squeeze(1)

            cam_norm = self._normalize(cam_up)
            layer_cams[name] = cam_norm
            region_confidences[name] = self._compute_region_confidence(cam_norm, feat, G)

        region_confidences['layer4'] = self._compute_region_confidence(cam_layer4, layer4_feat, G)

        edge_map = None
        if self.use_edge_aware:
            edge_map = self._detect_edge_regions(cam_layer4, G)

        fused_cam = self._region_fusion(
            layer_cams, region_confidences, layer4_attention,
            edge_map, target_h, target_w, G,
        )
        fused_cam = self._normalize(fused_cam)

        result = {
            'cam': fused_cam.detach().cpu().numpy().astype(np.float32)
        }

        if return_components:
            result.update({
                'layer4_umt_cam': umt_cam_result,
                'layer_cams': {k: v.detach().cpu().numpy() for k, v in layer_cams.items()},
                'region_confidences': {k: v.detach().cpu().numpy() for k, v in region_confidences.items()},
                'edge_map': edge_map.detach().cpu().numpy() if edge_map is not None else None,
            })

        return result

    def _compute_region_confidence(
            self,
            cam: torch.Tensor,
            feature_maps: torch.Tensor,
            G: int,
    ) -> torch.Tensor:
        B, H, W = cam.shape
        device = cam.device
        rH, rW = H // G, W // G

        confidences = torch.zeros(B, G, G, device=device)

        if feature_maps.shape[2:] != (H, W):
            feat_up = F.interpolate(feature_maps, size=(H, W), mode='bilinear', align_corners=False)
        else:
            feat_up = feature_maps

        for i in range(G):
            for j in range(G):
                region_feat = feat_up[:, :, i * rH:(i + 1) * rH, j * rW:(j + 1) * rW]
                region_cam = cam[:, i * rH:(i + 1) * rH, j * rW:(j + 1) * rW]

                if self.use_channel_variance:
                    region_channel_mean = region_feat.mean(dim=(2, 3))
                    channel_std = region_channel_mean.std(dim=1)
                    activation_strength = region_cam.mean(dim=(1, 2))
                    confidence = channel_std * (activation_strength + 0.1)
                else:
                    region_flat = region_cam.reshape(B, -1)
                    region_sum = region_flat.sum(dim=1, keepdim=True) + 1e-7
                    region_prob = region_flat / region_sum
                    entropy = -(region_prob * torch.log(region_prob + 1e-7)).sum(dim=1)
                    max_entropy = np.log(rH * rW)
                    uncertainty = (entropy / max_entropy).clamp(0, 1)
                    confidence = 1 - uncertainty

                confidences[:, i, j] = confidence

        return self._normalize_2d(confidences)

    def _region_fusion(
            self,
            layer_cams: Dict[str, torch.Tensor],
            region_confidences: Dict[str, torch.Tensor],
            layer4_attention: torch.Tensor,
            edge_map: Optional[torch.Tensor],
            H: int, W: int, G: int,
    ) -> torch.Tensor:
        B = layer4_attention.shape[0]
        device = layer4_attention.device
        layer_names = ['layer1', 'layer2', 'layer3', 'layer4']
        rH, rW = H // G, W // G

        scores = torch.zeros(B, 4, G, G, device=device)

        for l_idx, name in enumerate(layer_names):
            if name not in region_confidences:
                continue
            conf = region_confidences[name]
            prior = self.prior_weights[l_idx]
            attention = layer4_attention if name != 'layer4' else torch.ones_like(layer4_attention)
            scores[:, l_idx] = conf * attention * prior

        if self.use_cross_layer_filter:
            layer4_cam = layer_cams['layer4']
            layer4_region_activation = torch.zeros(B, G, G, device=device)
            for i in range(G):
                for j in range(G):
                    region_mean = layer4_cam[:, i * rH:(i + 1) * rH, j * rW:(j + 1) * rW].mean(dim=(1, 2))
                    layer4_region_activation[:, i, j] = region_mean
            layer4_region_activation = self._normalize_2d(layer4_region_activation)

            consistency_mask = torch.sigmoid((layer4_region_activation - self.cross_layer_threshold) * 10)
            decay_factor = consistency_mask + (1 - consistency_mask) * 0.1

            for l_idx, name in enumerate(['layer1', 'layer2', 'layer3']):
                if name in layer_cams:
                    scores[:, l_idx] = scores[:, l_idx] * decay_factor

        if self.use_edge_aware and edge_map is not None:
            edge_boost = 1 + (self.edge_boost_factor - 1) * edge_map
            for l_idx, name in enumerate(['layer1', 'layer2']):
                if name in layer_cams:
                    scores[:, l_idx] = scores[:, l_idx] * edge_boost

        weights = F.softmax(scores / self.temperature, dim=1)

        fused = torch.zeros(B, H, W, device=device)
        for i in range(G):
            for j in range(G):
                region_fused = torch.zeros(B, rH, rW, device=device)
                for l_idx, name in enumerate(layer_names):
                    if name not in layer_cams:
                        continue
                    w = weights[:, l_idx, i, j].view(B, 1, 1)
                    region_cam = layer_cams[name][:, i * rH:(i + 1) * rH, j * rW:(j + 1) * rW]
                    region_fused = region_fused + w * region_cam
                fused[:, i * rH:(i + 1) * rH, j * rW:(j + 1) * rW] = region_fused

        return fused

    def _normalize(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        x_flat = x.view(B, -1)
        x_min = x_flat.min(dim=1, keepdim=True)[0]
        x_max = x_flat.max(dim=1, keepdim=True)[0]
        return ((x_flat - x_min) / (x_max - x_min + 1e-7)).view_as(x)

    def _detect_edge_regions(self, cam: torch.Tensor, G: int) -> torch.Tensor:
        B, H, W = cam.shape
        device = cam.device
        rH, rW = H // G, W // G

        sobel_x = torch.tensor(
            [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
            dtype=torch.float32, device=device,
        ).view(1, 1, 3, 3)
        sobel_y = torch.tensor(
            [[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
            dtype=torch.float32, device=device,
        ).view(1, 1, 3, 3)

        cam_4d = cam.unsqueeze(1)
        grad_x = F.conv2d(cam_4d, sobel_x, padding=1)
        grad_y = F.conv2d(cam_4d, sobel_y, padding=1)
        gradient_magnitude = torch.sqrt(grad_x ** 2 + grad_y ** 2 + 1e-7).squeeze(1)

        edge_strength = torch.zeros(B, G, G, device=device)
        for i in range(G):
            for j in range(G):
                region_grad = gradient_magnitude[:, i * rH:(i + 1) * rH, j * rW:(j + 1) * rW]
                edge_strength[:, i, j] = region_grad.mean(dim=(1, 2))

        return self._normalize_2d(edge_strength)

    def _normalize_2d(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        x_flat = x.view(B, -1)
        x_min = x_flat.min(dim=1, keepdim=True)[0]
        x_max = x_flat.max(dim=1, keepdim=True)[0]
        return ((x_flat - x_min) / (x_max - x_min + 1e-7)).view_as(x)