import yaml
from . import config as cfg
from .models import LocalModel


def load(path, device):
    import torch
    from .emotion_net.model import Emotion2vec

    torch.set_num_threads(cfg.THREADS)
    labels = [s.split("/")[-1].replace("<unk>", "unknown")
              for s in (path / "tokens.txt").read_text(encoding="utf8").splitlines()]
    config = yaml.safe_load((path / "config.yaml").read_text(encoding="utf8"))
    config["model_conf"]["norm_eps"] = float(config["model_conf"]["norm_eps"])
    config["model_conf"]["modalities"]["audio"]["decoder"] = None  # Pretraining-only head.
    model = Emotion2vec(model_conf=config["model_conf"], vocab_size=len(labels))
    state = torch.load(path / "model.pt", weights_only=True, map_location="cpu", mmap=True)
    state = state.get("state_dict", state.get("model", state))
    # The publisher's scope_map allows weights with a d2v_model. prefix.
    mapped = {}
    for key in model.state_dict():
        source = key if key in state else "d2v_model." + key
        mapped[key] = state[source]
    model.load_state_dict(mapped, strict=True)
    return model.eval(), labels


emotion = LocalModel("emotion", load)


def classify(samples):
    def run(pair):
        import torch
        model, labels = pair
        with torch.inference_mode():
            x = torch.from_numpy(samples.copy())
            if model.cfg.normalize:
                x = torch.nn.functional.layer_norm(x, x.shape)
            features = model.extract_features(x[None, :])["x"]
            scores = model.proj(features.mean(dim=1)).softmax(dim=-1)[0]
            i = int(scores.argmax())
            return {"label": labels[i], "model_score": round(float(scores[i]), 3)}
    return emotion.call(run)

