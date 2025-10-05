python -u experiments/run_humaneval.py \
  --train_seed {SEED} \
  --hparams '[0.2, 1, 1e-3, 2, 0.4, 0]'


python -u experiments/run_math.py \
  --train_seed {SEED} \
  --hparams '[0.2, 1, 2e-4, 2, 0.4, 0]'

python -u experiments/run_mmlu.py \
  --train_seed {SEED} \
  --hparams '[0.2, 2, 5e-4, 2, 0.4, 0]'
