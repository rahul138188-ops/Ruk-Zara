The architecture files in this directory originate from the FunASR 1.2.7 Python distribution (funasr/models/emotion2vec), based on the emotion2vec project, with the upstream copyright and license notices retained. See LICENSE.

Local changes switch module imports to relative paths, omit FunASR registration, training CLI, general file loading and export entry points, and expand the fixed Plus Base feature extractor specification without evaluating a Python expression. The application uses the checkpoint's learned feature encoder and nine-way output head. It omits the unused, unshipped pretraining decoder. The application loader requires every inference parameter to be present and shape-compatible.

The utterance readout follows the upstream inference implementation: waveform layer normalization, encoder features, temporal mean, trained linear head, softmax and labels from the checkpoint. The original distribution and authors are available at https://pypi.org/project/funasr/1.2.7/ and https://github.com/ddlBoJack/emotion2vec .

