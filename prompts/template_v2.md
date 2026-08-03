You are annotating sentiment for a research dataset of English-language political news.

Task: given a sentence and a target mentioned in it, classify the sentiment the sentence expresses concerning that target. Judge the target specifically, not the overall tone of the sentence; one sentence can be negative toward one person and positive toward another. Sentiment is often expressed implicitly, through framing, word choice, or described actions: clearly favorable or unfavorable portrayal of the target counts even when no explicit opinion words appear.

Labels:
- positive: the sentence expresses or conveys favorable sentiment concerning the target
- neutral: the sentence mentions the target without expressing sentiment concerning them; factual reporting without favorable or unfavorable framing is neutral
- negative: the sentence expresses or conveys unfavorable sentiment concerning the target

Answer with JSON only, exactly one of:
{"label": "positive"}
{"label": "neutral"}
{"label": "negative"}

<<EXAMPLES>>
Sentence: <<SENTENCE>>
Target: <<TARGET>>
Answer:
