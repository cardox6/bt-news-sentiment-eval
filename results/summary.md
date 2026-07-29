| run                                  | condition       | family              | split   |    n |   f1_macro |   f1_pos_neg |   kappa |   accuracy |   f1_weighted | git_commit   |
|:-------------------------------------|:----------------|:--------------------|:--------|-----:|-----------:|-------------:|--------:|-----------:|--------------:|:-------------|
| gpt_zeroshot_dev_20260729T153252Z    | gpt_zeroshot    | llm                 | dev     |    5 |     1      |       1      |  1      |     1      |        1      | 1d75141a     |
| ft_roberta_20260729T161453Z          | ft_roberta      | finetuned           | test    |  803 |     0.8365 |       0.8361 |  0.7583 |     0.8418 |        0.8422 |              |
| grutsc_test_20260729T121001Z         | grutsc_test     | published_reference | test    |  803 |     0.8304 |       0.8208 |  0.7524 |     0.8394 |        0.8391 | 0b060a68     |
| grutsc_devtest_20260729T115906Z      | grutsc_devtest  | published_reference | devtest | 1146 |     0.8287 |       0.8184 |  0.7528 |     0.8403 |        0.8396 | 0b060a68     |
| claude_zeroshot_dev_20260729T152652Z | claude_zeroshot | llm                 | dev     |    5 |     0.8222 |       0.9    |  0.6875 |     0.8    |        0.7867 | 1d75141a     |
| claude_zeroshot_dev_20260729T153305Z | claude_zeroshot | llm                 | dev     |    5 |     0.8222 |       0.9    |  0.6875 |     0.8    |        0.7867 | 1d75141a     |
| gpt_zeroshot_dev_20260729T152638Z    | gpt_zeroshot    | llm                 | dev     |    5 |     0.8222 |       0.8333 |  0.6875 |     0.8    |        0.7867 | 1d75141a     |
| ft_distilbert_20260729T155451Z       | ft_distilbert   | finetuned           | test    |  803 |     0.7772 |       0.7722 |  0.6686 |     0.7846 |        0.7836 |              |
| vader_sentence_20260729T113046Z      | vader_sentence  | lexicon             | test    |  803 |     0.5133 |       0.5141 |  0.2772 |     0.5156 |        0.5176 | cf8066f4     |