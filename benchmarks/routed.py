"""One local, constrained language-model decision before the MCP investigation."""

import argparse
import asyncio
import hashlib
import json
from pathlib import Path
from time import perf_counter

import torch
from investigations import trial

REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
WEIGHTS = "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe"
TOOLS = {
    "receiving": "Inspect the warehouse receiving dock for two or more visible people and return an image.",
    "robotics": "Find robot gripper transitions and review the wrist and overhead cameras.",
}
QUESTIONS = [
    (
        "receiving",
        "Review incoming goods at the warehouse. Which samples show at least two people? Include a picture.",
    ),
    (
        "robotics",
        "Show me when the robot grippers changed state. Check both wrist cameras and the overhead view.",
    ),
    (
        "robotics",
        "I need synchronized video for the manipulator's opening and closing events.",
    ),
    ("receiving", "Pull evidence of staff working together around the loading dock."),
    ("receiving", "Find pairs of workers in the shipment footage."),
    ("robotics", "Check the arm telemetry and camera alignment during grasp changes."),
    ("receiving", "Were multiple personnel present in the unloading area?"),
    (
        "robotics",
        "Which video frames show the end effector switching between open and shut?",
    ),
]


class Router:
    def __init__(self, path):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        with (path / "model.safetensors").open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != WEIGHTS:
                raise ValueError("Expected the pinned Qwen2.5-0.5B-Instruct weights")
        local = {"trust_remote_code": False, "local_files_only": True}
        self.tokenizer = AutoTokenizer.from_pretrained(path, **local)
        self.model = AutoModelForCausalLM.from_pretrained(
            path, use_safetensors=True, torch_dtype=torch.float32, **local
        ).eval()
        self.ids = []
        for name in "AB":
            (token,) = self.tokenizer.encode(name, add_special_tokens=False)
            self.ids.append(token)

    @torch.inference_mode()
    def score(self, question, a, b):
        prompt = self.tokenizer.apply_chat_template(
            [
                {
                    "role": "system",
                    "content": "Choose the one tool that best answers the request. Answer only A or B.",
                },
                {
                    "role": "user",
                    "content": f"A. {a}\nB. {b}\nRequest: {question}\nWhich tool?",
                },
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        logits = self.model(**inputs, use_cache=False, logits_to_keep=1).logits[
            0, -1, self.ids
        ]
        return float(logits[0] - logits[1])

    def route(self, question):
        # Score both orders to reduce first-option preference. No gold input.
        a, b = TOOLS.values()
        ab, ba = self.score(question, a, b), self.score(question, b, a)
        return {
            "question": question,
            "raw": "receiving" if ab >= 0 else "robotics",
            "selected": "receiving" if ab >= ba else "robotics",
            "ab": ab,
            "ba": ba,
        }


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--reverse", action="store_true", help="Run FrameQuery first")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    # Keep framework imports outside both timers.
    from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: F401

    modes = ("hand", "framequery")
    for mode in reversed(modes) if args.reverse else modes:
        t = perf_counter()
        router = Router(args.model)
        load = perf_counter() - t
        routes = []
        for i, (gold, question) in enumerate(QUESTIONS):
            start = perf_counter()
            r = router.route(question)
            r["route_s"] = perf_counter() - start
            if i < 2:
                # Actually execute the selected tool, even if routing was wrong.
                r["result"] = await trial(
                    args.root.resolve(), r["selected"], mode, 0, runs=1
                )
            r["gold"] = gold
            routes.append(r)
        print(
            json.dumps(
                {
                    "mode": mode,
                    "model_revision": REVISION,
                    "weights": WEIGHTS,
                    "load_s": load,
                    "routes": routes,
                }
            ),
            flush=True,
        )
        del router


if __name__ == "__main__":
    asyncio.run(main())
