# Model artifacts

- `arabic_char_cnn.pt`: trained weights plus the class mapping and training metadata
  (epoch, history, hyper-parameters). 2.7 MB. Produced by `python -m src.train --epochs 10`.
- `class_mapping.json`: model output index (0..27) -> AHCD label (1..28) -> Arabic letter.
- `train_history.json`: per-epoch loss, accuracy and wall-clock time for the recorded run.

Load with `src.model.load_model`, which returns the network in eval mode and the class
mapping stored inside the checkpoint.
