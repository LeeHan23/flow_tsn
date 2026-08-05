"""Smoke test for two_stream_fusion.py's wiring -- not a training script.
Run: mamba run -n mimic python3 test_two_stream_fusion.py
Checks the parts most likely to silently break (shape mismatches between
TSNDataSetFusion and TSN_TwoStream, optimizer param-group coverage) without
running a full epoch. Needs a GPU and the real mimic_frames/mimic_flow data.
"""
import torch

import two_stream_fusion as tsf


def main():
    model = tsf.TSN_TwoStream(num_segments=5, base_model='resnet101',
                               consensus_type='avg', partial_bn=True)
    model = torch.nn.DataParallel(model).cuda()

    train_loader, val_loader, test_loader = tsf.build_dataloaders(
        tsf._PROJECT_ROOT + '/mimic_train_list.txt',
        tsf._PROJECT_ROOT + '/mimic_val_list.txt',
        tsf._PROJECT_ROOT + '/mimic_frames',
        tsf._PROJECT_ROOT + '/mimic_flow',
        model.module, num_segments=5, batch_size=2, workers=0, test_list=None)
    assert test_loader is None, "test_list=None should skip building a test_loader"

    rgb_input, flow_input, target = next(iter(train_loader))
    assert rgb_input.shape == (2, 5 * 3, 224, 224), rgb_input.shape
    assert flow_input.shape == (2, 5 * 5 * 2, 224, 224), flow_input.shape

    model.module.partialBN(True)
    model.train()
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([1.0]).cuda()).cuda()
    output = model(rgb_input, flow_input)
    assert output.shape == (2, 1), output.shape

    loss = criterion(output, target.cuda().view(-1, 1).float())
    assert torch.isfinite(loss), "loss is not finite"
    loss.backward()

    rgb_backbone = list(model.module.rgb_stream.base_model.parameters())
    flow_backbone = list(model.module.flow_stream.base_model.parameters())
    head_params = list(model.module.fusion_head.parameters())
    assert any(p.grad is not None for p in rgb_backbone), "rgb backbone got no gradient"
    assert any(p.grad is not None for p in flow_backbone), "flow backbone got no gradient"
    assert all(p.grad is not None for p in head_params), "fusion head got no gradient"

    all_params = {id(p) for p in model.parameters()}
    covered = {id(p) for p in rgb_backbone + flow_backbone + head_params}
    # The 2 unused per-stream new_fc heads (return_features=True bypasses them,
    # see TSN_TwoStream's docstring) are the only params correctly left out.
    uncovered = all_params - covered
    assert len(uncovered) == 12, f"expected 12 uncovered (2x new_fc), got {len(uncovered)}"

    print("two_stream_fusion.py smoke test passed.")


if __name__ == '__main__':
    main()
