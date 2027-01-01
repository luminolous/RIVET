---
license: apache-2.0
language: en
pipeline_tag: robotics
tags:
- robotics
- mujoco
- imitation-learning
- simulation
---

# RIVET

Trained weights of [RIVET](https://github.com/luminolous/RIVET), a simulated workbench assistant that follows English instructions. A 7-joint arm with a three-finger hand fetches, sorts and tidies small objects in MuJoCo.

Everything is simulation. Nothing was tried on real hardware, and these weights are not meant to drive a real robot.

## Files

| File | Contents | Parameters | SHA-256 |
| --- | --- | --- | --- |
{{weight_rows}}

The policy file also holds the two networks that find the objects in the camera images. The reader needs the frozen sentence encoder [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), which is not included here; the script below downloads it from its authors.

## Use

The weights only work with the code of the repository:

```bash
git clone https://github.com/luminolous/RIVET.git
cd RIVET
pip install -e ".[plot,train,language]"
python scripts/download_weights.py
python scripts/demo_instruction.py
```

## What goes in and out

- **Policy.** Gets the images of a wrist camera and an overhead camera, the joint state, and a structured command such as `sort nut right_bin`. Gives the next 16 poses of the hand and the fingers, ten per second. Exact object poses are never an input.
- **Reader.** Turns an English sentence into such a command, or refuses it. The policy does not see the sentence.

## Training

The policy learned from 600 recorded commands of a classical controller that reads exact object poses. The recorded poses were used as labels for the networks that find the objects. The reader learned from sentences that an AI helped to write.

## Results

Success in 100 new simulated scenes per task:

{{comparison_table}}

Time and jerk are given as policy / classical controller. The time per object counts only scenes that both solved.

The reader was tested three times with new sentences, by other AIs and not by human users, and improved after the first and the second test. These weights are those of test 3. **Bold** marks a missed limit:

{{language_table}}

Objects the policy never learned, told as the most similar known one:

{{new_object_table}}

All results, with pictures of failures: [docs/results.md](https://github.com/luminolous/RIVET/blob/main/docs/results.md).

## Limits

- Ten kinds of objects. Other objects are usually not found.
- One command at a time, in English. Objects are known by their names, not by what they are for.
- Tidying fails in about one scene of five, mostly because an object tips over or something is touched.
- Objects are rigid and simplified, the light never changes, and the joint sensors are ideal.

## License

Apache License 2.0, like the repository.
