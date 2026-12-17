# Five-minute demonstration

**First minute** · Open the notebook. Show the file counts, class distribution and scatter plot. Explain why measuring one feature alone can confuse varieties. These inputs are numerical descriptors from a kernel analysis process. The app cannot identify wheat from a photograph.

**Second minute** · Show build_model in train.py. Seven inputs feed 32 and 16 ReLU units and three softmax outputs. The saved normalization layer scales features using statistics learned from the training rows. Explain that each output index maps back to a variety.

**Third minute** · Open GrainSight in MLflow. Compare cv_macro_f1 on the latest four candidate runs. Show a history CSV and the final model artifact. Wide won by a small margin. The best epochs 88, 120, 67 and 120 have median 104. That is why the final fit used 104 epochs.

**Fourth minute** · Show the results tab. Read the first row of the matrix aloud. Of 13 Kama kernels, 10 were correct, one was labelled Rosa and two Canadian. Discuss the gap between validation and test scores.

**Fifth minute** · Change examples, edit a value, demonstrate reset and upload results/examples.csv. Download the predictions. Explain why a high model score on a training example is weak evidence of generalization.

## Questions to practice

**Why a small numerical dataset?** It allows repeated controlled comparisons on a laptop and makes preprocessing and deployment easy to audit. The trade-off is uncertainty about performance outside the sample.

**Why logistic regression?** It tests how far a simple linear boundary can go. Its validation score was close. A neural network was required for the project.

**Why subtract one?** Output positions are numbered 0, 1 and 2. Sparse categorical cross-entropy accepts integer labels and penalizes assigning little probability to the correct position.

**Why use ReLU and softmax?** ReLU keeps positive values and clips negatives to zero. Without nonlinearities, stacked dense layers would still be a linear transformation plus bias. Softmax maps three scores to positive values summing to one.

**What is learned?** Backpropagation computes loss gradients. Adam uses gradients and running statistics to update weights and biases. A batch is one group of examples per update. An epoch is one pass through the training data.

**How many trainable parameters?** The selected network has (7+1)×32 + (32+1)×16 + (16+1)×3 = 835. The extra one per input group accounts for biases. Normalization statistics are separate.

**What does dropout do?** During training the dropout candidate randomly switches off 20% of first-layer activations on average. It did not improve mean validation F1. The selected network uses rate zero.

**Why macro F1?** Precision asks how often predictions for one class were right. Recall asks how many actual members were recovered. F1 is their harmonic mean. Macro F1 averages the three class scores equally.

**Why is test accuracy lower?** We used validation for early stopping and model selection. That can make validation optimistic. The test sample is also small. We cannot isolate a single cause. Changing the split after seeing the test result would undermine the evaluation.

**What makes this MLOps?** The repository records the code, dependencies and data. MLflow records settings, scores and artifacts. A saved model packages the transformation with the weights. Automated tests replay the predictions. The app serves inference locally. Cloud hosting is the remaining operational step.

**What went wrong during development?** A dependency conflict blocked MLflow startup. Another incompatible version prevented model saving. Pinning SQLAlchemy and Keras restored the workflow. The older failed run is retained locally. The final run was verified by reloading the model and replaying all test rows.

Review the code yourself and describe any AI assistance accurately according to course rules.
