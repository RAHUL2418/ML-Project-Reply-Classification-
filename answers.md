1. If you only had 200 labeled replies, how would you improve the model without collecting thousands more?
With a small dataset, I would use data augmentation techniques like paraphrasing or back-translation to increase training examples. I could also leverage a pre-trained transformer like DistilBERT and fine-tune it (transfer learning), since it already understands language patterns and needs fewer labeled examples to perform well.

2. How would you ensure your reply classifier doesn’t produce biased or unsafe outputs in production?
I would carefully check the training data for imbalances or offensive content and remove any biased examples. I would also include validation tests, monitor predictions in production, and apply filters or rules to catch unsafe outputs before sending them to users.

3. Suppose you want to generate personalized cold email openers using an LLM. What prompt design strategies would you use to keep outputs relevant and non-generic?
I would include specific context in the prompt, such as the recipient’s name, role, company, or recent achievements. I would clearly instruct the model to make the email concise, engaging, and tailored, and provide examples of the tone and style I want.