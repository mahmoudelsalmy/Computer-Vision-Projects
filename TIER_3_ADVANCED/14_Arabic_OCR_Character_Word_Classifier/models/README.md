# Model artifacts

- `arabic_char_cnn.pt`: trained weights plus the class mapping and training metadata
  (epoch, history, hyper-parameters). About 2.7 MB. **Not committed.** It is produced by
  `python -m src.train --epochs 10`, which writes it here by default
  (`--checkpoint` changes the path), and it is git-ignored by the `*.pt` rule in the
  repository `.gitignore`.
- `class_mapping.json`: model output index (0..27) -> AHCD label (1..28) -> Arabic letter.
- `train_history.json`: per-epoch loss, accuracy and wall-clock time for the recorded run.

Load with `src.model.load_model`, which returns the network in eval mode and the class
mapping stored inside the checkpoint. Both `src/evaluate.py` and `src/main.py` default to
`models/arabic_char_cnn.pt`, so train once per checkout before evaluating or classifying;
without the file `load_model` raises `FileNotFoundError` naming the path.
