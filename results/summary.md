| run                                  | condition       | family              | split   |    n |   f1_macro |   f1_pos_neg |   kappa |   accuracy |   f1_weighted | git_commit   |
|:-------------------------------------|:----------------|:--------------------|:--------|-----:|-----------:|-------------:|--------:|-----------:|--------------:|:-------------|
| gpt_fewshot5_dev_20260803T121412Z    | gpt_fewshot5    | llm                 | dev     |  343 |     0.8703 |       0.8817 |  0.8064 |     0.8746 |        0.8741 | 1a346357     |
| gpt_zeroshot_dev_20260802T162738Z    | gpt_zeroshot    | llm                 | dev     |  343 |     0.8442 |       0.8447 |  0.7808 |     0.8601 |        0.859  | 1a346357     |
| gpt_zeroshot_dev_20260803T120716Z    | gpt_zeroshot    | llm                 | dev     |  343 |     0.8421 |       0.8489 |  0.7681 |     0.8513 |        0.851  | 1a346357     |
| gpt_fewshot5_dev_20260802T163301Z    | gpt_fewshot5    | llm                 | dev     |  343 |     0.8419 |       0.853  |  0.7649 |     0.8484 |        0.8477 | 1a346357     |
| ft_roberta_20260729T161453Z          | ft_roberta      | finetuned           | test    |  803 |     0.8365 |       0.8361 |  0.7583 |     0.8418 |        0.8422 |              |
| grutsc_test_20260729T121001Z         | grutsc_test     | published_reference | test    |  803 |     0.8304 |       0.8208 |  0.7524 |     0.8394 |        0.8391 | 0b060a68     |
| grutsc_devtest_20260729T115906Z      | grutsc_devtest  | published_reference | devtest | 1146 |     0.8287 |       0.8184 |  0.7528 |     0.8403 |        0.8396 | 0b060a68     |
| claude_zeroshot_dev_20260803T122626Z | claude_zeroshot | llm                 | dev     |  343 |     0.8248 |       0.8237 |  0.7475 |     0.8397 |        0.8381 | 1a346357     |
| gpt_fewshot5_20260803T135359Z        | gpt_fewshot5    | llm                 | test    |  803 |     0.8213 |       0.8371 |  0.7263 |     0.8207 |        0.8202 | b4152700     |
| gpt_zeroshot_20260803T133813Z        | gpt_zeroshot    | llm                 | test    |  803 |     0.8125 |       0.8222 |  0.7082 |     0.812  |        0.8133 | b4152700     |
| claude_fewshot5_dev_20260803T123916Z | claude_fewshot5 | llm                 | dev     |  343 |     0.7965 |       0.7875 |  0.722  |     0.8251 |        0.8197 | 1a346357     |
| claude_fewshot5_20260803T145845Z     | claude_fewshot5 | llm                 | test    |  803 |     0.7906 |       0.7889 |  0.6851 |     0.7995 |        0.7983 | b4152700     |
| claude_zeroshot_20260803T142800Z     | claude_zeroshot | llm                 | test    |  803 |     0.7903 |       0.7863 |  0.687  |     0.8007 |        0.7993 | b4152700     |
| claude_zeroshot_dev_20260802T164219Z | claude_zeroshot | llm                 | dev     |  343 |     0.7876 |       0.7724 |  0.7164 |     0.8222 |        0.8145 | 1a346357     |
| ft_distilbert_20260729T155451Z       | ft_distilbert   | finetuned           | test    |  803 |     0.7772 |       0.7722 |  0.6686 |     0.7846 |        0.7836 |              |
| claude_fewshot5_dev_20260802T165112Z | claude_fewshot5 | llm                 | dev     |  343 |     0.7674 |       0.7487 |  0.6871 |     0.8047 |        0.7955 | 1a346357     |
| vader_sentence_20260729T113046Z      | vader_sentence  | lexicon             | test    |  803 |     0.5133 |       0.5141 |  0.2772 |     0.5156 |        0.5176 | cf8066f4     |