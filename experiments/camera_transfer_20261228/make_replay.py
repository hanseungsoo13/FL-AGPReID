from pathlib import Path
src=Path('fastreid/federated/resnet_training.py').read_text()
old='def _validate_resume(checkpoint, cfg):'
assert src.count(old)==1
src=src.replace(old,'def _validate_resume_original(checkpoint, cfg):',1)
old='def restore_resume(checkpoint, cfg, device):'
assert src.count(old)==1
src=src.replace(old,'def _validate_resume(checkpoint, cfg):\n    pass  # same original checkpoint settings; one analysis round only\n\n'+old,1)
old='            states.append(local_state)'
assert src.count(old)==1
src=src.replace(old,"            torch.save(local_state, out / ('local_cam%s.pth' % cam))\n"+old,1)
old='        global_state = weighted_state(states, weights)'
assert src.count(old)==1
src=src.replace(old,old+"\n        torch.save(global_state, out / 'aggregated.pth')",1)
old='    run_rounds(start_round, cfg[\'ROUNDS\'], train_round)'
assert src.count(old)==1
src=src.replace(old,"    run_rounds(start_round, start_round + 1, train_round)",1)
Path('experiments/camera_transfer_20261228/replay_engine.py').write_text(src)
