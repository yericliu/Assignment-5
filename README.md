# Assignment 5
The goal is to answer a question with a bullet (•) at the start. I used the Module 9 GPT-2 model and fine-tuned its final layer normalization on 70 single-turn Nectar questions. The target was the highest-ranked answer for each question. I then used a REINFORCE update based on the Module 11 policy-gradient example. The reward is 1 if the sampled opening token is a bullet and 0 otherwise. The update learns a first-token logit bias. The API decodes the response from the model without inserting a bullet into the text.

On eight held-out Nectar questions, 0/8 greedy responses started with the bullet before RL and 8/8 did after RL. This measures formatting only.

## Run
From this directory:
```sh
docker build -t assignment5 .
docker run --rm -p 8000:8000 assignment5
```
The build downloads the pinned GPT-2 base weights. The trained QA and RL parameters are in checkpoint.json. Open http://localhost:8000/docs or send a request:
```sh
curl -X POST http://localhost:8000/generate_with_rl -H "Content-Type: application/json" -d '{"start_word":"Why do plants need water?","length":32}'
```
Use the same request at /generate_with_llm for the QA model before RL.

To reproduce training in the image, run:
```sh
docker run --rm -v "$PWD:/output" assignment5 sh -c 'python train.py && cp checkpoint.json /output/checkpoint.json'
```
Training retrieves the Nectar examples online. It uses seed 17 and freezes the base weights so the saved checkpoint is small.
