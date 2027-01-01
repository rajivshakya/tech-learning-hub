# Artificial Intelligence (AI), Machine Learning (ML), Deep Learning (DL), Generative AI, Tokens and Tokenization

## 1. Introduction to Artificial Intelligence

### What is AI?

**Artificial Intelligence (AI)** is a branch of computer science that
focuses on building systems that can perform tasks that normally require
human intelligence. Examples include understanding language, recognizing
images, making predictions, solving problems, and taking decisions.

Examples: - A navigation app suggesting the fastest route. - A voice
assistant understanding a spoken request. - An email service detecting
spam. - A chatbot answering questions. - A camera recognizing faces or
objects.

AI is the broad field. Machine Learning, Deep Learning, and Generative
AI are important concepts or approaches within the AI ecosystem.

### Types or categories of AI

A common conceptual classification is:

1.  **Narrow AI (Weak AI):** Designed for a specific task, such as
    translation, recommendation, or image recognition. Most AI
    applications today fall into this category.
2.  **General AI (AGI):** A hypothetical form of AI that could learn and
    perform a broad range of intellectual tasks at a human-like level.
    It has not been achieved.
3.  **Super AI:** A hypothetical future intelligence that would exceed
    human capabilities across most intellectual areas.

Another classification describes AI by capability or behavior, but the
categories above are sufficient for an introductory session.

## 2. Machine Learning (ML)

### What is Machine Learning?

**Machine Learning is a subset of AI in which a computer system learns
patterns from data and uses those patterns to make predictions or
decisions, rather than relying only on explicitly written rules.**

Traditional programming: - A developer writes rules. - The computer
applies those rules to input. - The computer produces output.

Machine Learning: - We provide examples or data. - A learning algorithm
identifies patterns in the data. - The trained model uses those patterns
to make predictions on new data.

### Example: Predicting house prices

Suppose we have historical data:

    Area (sq. ft.)   Bedrooms      Price
  ---------------- ---------- ----------
               800          2   ₹30 lakh
             1,000          2   ₹38 lakh
             1,200          3   ₹48 lakh
             1,500          3   ₹60 lakh

An ML algorithm can learn the relationship between area, bedrooms, and
price. When we provide details of a new house, the trained model
estimates its price.

The model does not simply memorize the table. Ideally, it learns a
pattern that generalizes to houses it has not seen before.

### Important ML terminology

-   **Dataset:** A collection of data used for learning or evaluation.
-   **Feature:** An input variable, such as house area or number of
    bedrooms.
-   **Label/Target:** The value we want to predict, such as house price.
-   **Algorithm:** The learning procedure used to find patterns.
-   **Model:** The learned result produced by training an algorithm.
-   **Training:** The process of learning from data.
-   **Inference:** Using a trained model to make a prediction on new
    input.
-   **Accuracy:** One measure of how often a classifier predicts
    correctly. Other metrics may be more useful depending on the
    problem.

## 3. Main types of Machine Learning

The three commonly taught learning approaches are supervised learning,
unsupervised learning, and reinforcement learning.

### 3.1 Supervised Learning

**Supervised learning trains a model using labelled examples.** Each
training example includes input data and the correct answer (label or
target).

Example: Email spam detection.

  Email content (input)      Label
  -------------------------- ----------
  "You have won a prize"     Spam
  "Meeting at 10 AM"         Not spam
  "Claim your free reward"   Spam

The model learns patterns associated with each label. Later, it predicts
whether a new email is spam.

Common supervised learning tasks:

-   **Classification:** Predicting a category, such as spam/not spam or
    positive/negative.
-   **Regression:** Predicting a numerical value, such as house price or
    temperature.

Other examples: - Predicting whether a customer may leave a service. -
Predicting delivery time. - Detecting fraudulent transactions.

### 3.2 Unsupervised Learning

**Unsupervised learning uses data without supplied labels.** The model
tries to discover structure, similarities, groups, or patterns in the
data.

Example: Customer segmentation.

A business has customer information such as purchase frequency,
spending, and product preferences, but no pre-assigned customer groups.
A clustering algorithm may discover groups such as: - Frequent,
high-spending customers. - Occasional customers. - Customers who buy
only during discounts.

Common unsupervised learning tasks:

-   **Clustering:** Grouping similar data points.
-   **Dimensionality reduction:** Representing data with fewer variables
    while retaining useful information.
-   **Association analysis:** Finding items or events that commonly
    occur together.

### 3.3 Reinforcement Learning (RL)

**Reinforcement learning is an approach in which an agent learns by
interacting with an environment and receiving rewards or penalties.** It
is not normally trained using a conventional dataset of
input-and-correct-answer pairs.

Core terms:

-   **Agent:** The learner or decision-maker.
-   **Environment:** The world or system the agent interacts with.
-   **State:** The current situation.
-   **Action:** A choice made by the agent.
-   **Reward:** Feedback indicating how useful an action or outcome was.
-   **Policy:** The strategy the agent learns for choosing actions.

Example: A robot learning to navigate a maze.

1.  The robot observes its current state.
2.  It chooses an action, such as moving left or right.
3.  The environment changes and provides feedback.
4.  Reaching the goal may give a positive reward; hitting an obstacle
    may give a penalty.
5.  Through repeated experience, the agent learns a policy that tends to
    achieve higher cumulative reward.

Important clarification: Reinforcement learning does not mean that no
information is provided at all. The agent is given an environment,
possible actions, observations or states, and a reward signal. It learns
from experience rather than being given the correct action for every
situation.

## 4. Deep Learning (DL)

### What is Deep Learning?

**Deep Learning is a subset of Machine Learning that uses neural
networks with multiple layers to learn complex patterns from data.**

The word "deep" refers to the multiple processing layers in a neural
network.

Deep learning is particularly useful for: - Image and video
recognition. - Speech recognition. - Natural language processing. -
Translation. - Generative AI.

### What is an Artificial Neural Network?

An Artificial Neural Network (ANN) is a computing model inspired loosely
by how biological neurons connect. It contains layers of connected units
often called neurons.

Typical structure:

1.  **Input layer:** Receives input features.
2.  **Hidden layers:** Process information and learn representations.
3.  **Output layer:** Produces a prediction or result.

During training, the network adjusts numerical parameters called weights
and biases to reduce its prediction error. A common training process
uses backpropagation and an optimization algorithm such as gradient
descent or Adam.

### Difference between ML and DL

  -----------------------------------------------------------------------
  Machine Learning                    Deep Learning
  ----------------------------------- -----------------------------------
  A broad area of AI.                 A subset of ML.

  Can use algorithms such as decision Uses multi-layer neural networks.
  trees, linear regression, and       
  support vector machines.            

  Often works well with smaller or    Often benefits from large datasets
  structured datasets, depending on   and substantial compute, especially
  the task.                           for complex tasks.

  Feature engineering may require     Can learn useful features
  more human involvement.             automatically from raw data,
                                      although data preparation still
                                      matters.

  May be easier and faster to train   Can require more computing
  for simpler problems.               resources and longer training.

  Often easier to interpret,          Some deep neural networks are
  depending on the model.             difficult to interpret.
  -----------------------------------------------------------------------

**Key relationship:** AI is the broad field; ML is a subset of AI; DL is
a subset of ML.

## 5. Generative AI (GenAI)

### What is Generative AI?

**Generative AI is a category of AI that can create new content based on
patterns learned during training.** It can generate text, images, audio,
video, and code.

Examples: - Writing an email or an article. - Generating an image from a
text description. - Summarizing a document. - Producing code from a
natural-language request. - Generating or transforming audio.

Generative AI systems are often based on deep learning. Many modern
text-generation systems use large language models (LLMs), while
image-generation systems may use diffusion models or other generative
architectures.

### What is an LLM?

A **Large Language Model (LLM)** is a model trained on large amounts of
text (and sometimes other data) to process and generate language. Many
modern LLMs use the Transformer architecture.

An LLM can: - Answer questions. - Summarize text. - Translate
languages. - Explain concepts. - Generate code. - Continue or transform
text.

An LLM generates output based on learned statistical patterns and the
context provided. It does not guarantee that every answer is true. It
can produce incorrect or fabricated information, so important outputs
should be verified.

### How does text generation work at a high level?

1.  The user enters a prompt.
2.  The text is converted into tokens.
3.  Tokens are converted into token IDs.
4.  The model processes the token IDs and context.
5.  The model predicts a probability distribution for the next token.
6.  A decoding strategy selects a token.
7.  The process repeats until a stopping condition is reached.
8.  The output token IDs are decoded back into text.

This is a simplified explanation. Real systems may also apply system
instructions, tools, safety checks, multimodal processing, and other
steps.

### Prompt and response

-   **Prompt:** The input or instructions provided to an AI model.
-   **Response/Completion:** The output generated by the model.
-   **Context:** Information available to the model while generating its
    response.
-   **Context window:** The amount of tokenized information a model can
    consider in a single interaction. Its size depends on the model.

## 6. Token, Tokenization, and Tokenizer

These three terms are related, but they do not mean the same thing.

### 6.1 What is a Token?

A **token** is a unit of text (or another data representation) that a
model processes. A token may represent: - A whole word. - Part of a
word. - Punctuation. - A space combined with text. - A special control
or formatting marker.

A token is not necessarily equal to one word or one character.

For example, the sentence:

`I love learning AI.`

might be split into tokens resembling:

`["I", " love", " learning", " AI", "."]`

The exact tokens depend on the tokenizer and vocabulary. The example
above is illustrative, not a guaranteed tokenization.

### 6.2 What is Tokenization?

**Tokenization is the process of splitting or converting input text into
tokens that a model can process.**

Example:

Text:

`Who is the PM of India?`

Possible illustrative token pieces:

`["Who", " is", " the", " PM", " of", " India", "?"]`

The actual token boundaries may differ.

### 6.3 What is a Tokenizer?

A **tokenizer** is the software or component that performs tokenization
and usually converts tokens to token IDs and token IDs back to text.

It commonly provides operations such as:

-   `encode(text)`: Converts text into a list of token IDs.
-   `decode(token_ids)`: Converts token IDs back into text.
-   `encode_single_token(token)`: In supported tokenizers, converts one
    known token into its ID.
-   `decode_single_token_bytes(token_id)`: In supported tokenizers,
    returns the bytes represented by a token ID.

### 6.4 What is a Token ID?

A **token ID** is the integer assigned to a token in a tokenizer's
vocabulary.

For example, a tokenizer might map a token to an integer such as `1234`.
The actual ID depends on the tokenizer vocabulary.

Important: - Token IDs are not universal. - The same text can have
different token IDs under different tokenizers. - A token ID is not a
secret code or a direct representation of a word's meaning. - You must
use the matching tokenizer to decode the IDs correctly.

### 6.5 Token vs Tokenization vs Tokenizer vs Token ID

  -----------------------------------------------------------------------
  Term                                Meaning
  ----------------------------------- -----------------------------------
  Token                               A unit produced by a tokenizer.

  Tokenization                        The process of converting text into
                                      tokens.

  Tokenizer                           The component/software that
                                      performs tokenization and
                                      encoding/decoding.

  Token ID                            The integer identifier assigned to
                                      a token in a vocabulary.
  -----------------------------------------------------------------------

## 7. Python practical: Find tokens and token IDs using tiktoken

`tiktoken` is a Python library that provides fast tokenization for
supported OpenAI model encodings.

### Step 1: Install the library

Run this command in a terminal:

``` bash
pip install tiktoken
```

### Step 2: Encode a prompt and inspect token IDs

``` python
import tiktoken

# Create a tokenizer for the encoding used by GPT-4
tokenizer = tiktoken.encoding_for_model("gpt-4")

prompt = "Who is the PM of India?"

# Convert text into token IDs
token_ids = tokenizer.encode(prompt)

print("Original prompt:", prompt)
print("Token IDs:", token_ids)

# Display each token and its corresponding ID
print("\nToken and Token ID:")
for token_id in token_ids:
    token_text = tokenizer.decode([token_id])
    print(f"Token: {token_text!r}, Token ID: {token_id}")
```

What happens here?

1.  `import tiktoken` imports the library.
2.  `encoding_for_model("gpt-4")` selects the encoding associated with
    the model name.
3.  `encode(prompt)` converts the prompt into a list of integer token
    IDs.
4.  `decode([token_id])` converts one token ID back into its text
    representation.
5.  The loop prints each token and its ID.

Note: A token can contain a leading space. The `!r` format makes spaces
and other invisible characters easier to notice in the output.

### Step 3: Decode token IDs back into text

If you already have a list of token IDs, you can decode them using the
same tokenizer:

``` python
import tiktoken

tokenizer = tiktoken.encoding_for_model("gpt-4")

# Example token IDs
response_ids = [33406, 9675, 315, 6890, 374, 35489, 41, 72, 13]

# Convert token IDs back into text
response = tokenizer.decode(response_ids)

print("Decoded response:", response)
```

**Important:** The sample IDs above are only an example. Their decoded
text depends on the exact tokenizer vocabulary. If you want to decode
IDs produced by another tokenizer or model, use that matching tokenizer.
Do not assume that arbitrary IDs represent a meaningful answer.

### Step 4: Complete example --- encode and decode

``` python
import tiktoken

# Create tokenizer
tokenizer = tiktoken.encoding_for_model("gpt-4")

# Input text
prompt = "Who is the PM of India?"

# Objective 1: Find token IDs
token_ids = tokenizer.encode(prompt)

print("Original Text:", prompt)
print("Token IDs:", token_ids)

print("\nIndividual Tokens:")
for token_id in token_ids:
    print(tokenizer.decode([token_id]), "->", token_id)

# Objective 2: Convert token IDs back into text
decoded_text = tokenizer.decode(token_ids)

print("\nDecoded Text:", decoded_text)

# Verify round trip
print("\nOriginal and decoded text are equal:", prompt == decoded_text)
```

Expected behavior: - The program prints the original prompt. - It prints
the token ID list. - It prints each token with its ID. - It decodes the
complete list and prints the original text again. - The final comparison
should normally be `True` for this ordinary text example.

### Useful tokenizer methods

  -----------------------------------------------------------------------
  Method                              Purpose
  ----------------------------------- -----------------------------------
  `tokenizer.encode(text)`            Converts text to token IDs.

  `tokenizer.decode(ids)`             Converts token IDs back to text.

  `tokenizer.n_vocab`                 Reports the vocabulary size for the
                                      encoding.

  `tokenizer.encode_ordinary(text)`   Encodes ordinary text without
                                      allowing special-token parsing.
  -----------------------------------------------------------------------

You can inspect the vocabulary size with:

``` python
print("Vocabulary size:", tokenizer.n_vocab)
```

## 8. Why do AI models use tokens instead of complete words?

Computers process numerical representations. Tokenization converts text
into manageable units that can be mapped to integer IDs and then to
vectors used by the model.

Subword tokenization is useful because: - It can represent common words
efficiently. - It can handle uncommon words by splitting them into
smaller pieces. - It can reduce the need to store every possible word as
a separate vocabulary entry. - It provides a consistent numerical input
format for the model.

For example, a long or unfamiliar word may be split into multiple
subword tokens rather than treated as one unknown word.

## 9. What are embeddings?

After tokenization, token IDs are generally mapped to **embeddings**:
numerical vectors that represent tokens in a form a neural network can
process.

For example: - Text is tokenized. - Token IDs are generated. - The
model's embedding layer maps IDs to vectors. - The neural network
processes those vectors in context.

An embedding is not the same as a token ID. A token ID is an integer
identifier; an embedding is a vector of learned numerical values.

## 10. Transformer architecture --- introductory overview

Many modern LLMs are based on the Transformer architecture.

Important concepts:

-   **Attention:** Helps the model determine which parts of the
    available context are relevant when processing a token.
-   **Self-attention:** Allows tokens in a sequence to relate to other
    tokens in that sequence.
-   **Positional information:** Helps the model represent token order.
-   **Layers:** Repeated processing blocks transform the token
    representations.
-   **Next-token prediction:** A common training objective for
    autoregressive language models.

Example:

In the sentence
`The animal did not cross the road because it was tired`, the model uses
context to interpret what `it` may refer to. Attention mechanisms help
it use relationships between tokens.

## 11. Training vs Inference

  -----------------------------------------------------------------------
  Training                            Inference
  ----------------------------------- -----------------------------------
  The model learns or updates its     A trained model is used to produce
  parameters.                         an output.

  Uses training data and an           Uses new input and the learned
  optimization process.               parameters.

  Can require substantial compute and Usually happens when a user sends a
  time.                               request.

  Example: Training a model to        Example: Asking the trained model
  classify images.                    to classify a new image.
  -----------------------------------------------------------------------

For a chatbot, pre-training and later fine-tuning or other adaptation
happen before the user sends a normal prompt. Generating an answer to
that prompt is inference.

## 12. Fine-tuning and RAG

Two useful concepts in modern AI applications:

### Fine-tuning

Fine-tuning means taking an already trained model and training it
further on a more specific dataset or task. It can help adapt a model's
behavior or performance to a particular use case.

Fine-tuning is not the same as simply adding information to a prompt.

### Retrieval-Augmented Generation (RAG)

RAG combines information retrieval with text generation.

A simplified RAG workflow:

1.  Documents are collected and divided into chunks.
2.  The chunks are converted into embeddings.
3.  The embeddings are stored in a searchable index or vector database.
4.  A user asks a question.
5.  The system retrieves relevant chunks.
6.  The retrieved content is supplied to the LLM as context.
7.  The LLM generates an answer using that context.

Example: An organization can use RAG to answer employee questions using
its internal policy documents.

**Fine-tuning vs RAG:** - Fine-tuning changes model parameters through
additional training. - RAG retrieves relevant external information at
question time and supplies it as context. - RAG is often useful when
information changes frequently or answers need to be grounded in a
document collection.

## 13. AI, ML, DL, and GenAI --- how they relate

The diagram below summarizes the relationship. AI is the broad field, ML is a subset of AI, and DL is a subset of ML. Generative AI is a capability/category that is commonly powered by deep learning; it is shown overlapping DL rather than as a strict nested subset because the terms describe different kinds of things.

![Relationship between AI, ML, DL and Generative AI](images/ai-ml-dl-genai-relationship.png)


``` text
Artificial Intelligence (AI)
|
+-- Machine Learning (ML)
|   |
|   +-- Deep Learning (DL)
|       |
|       +-- Many modern Generative AI approaches
|
+-- Other AI approaches
    +-- Rule-based systems
    +-- Search and planning
    +-- Knowledge representation
```

This diagram is a simplified teaching aid. Generative AI is a category
of systems and capabilities, not one single algorithm. Many modern GenAI
systems use deep learning, but not every AI system is generative and not
every ML model is deep learning.

## 14. Real-world examples

  Application                                       AI/ML concept
  ------------------------------------------------- ------------------------------------
  Email spam filter                                 Supervised ML classification
  Customer grouping                                 Unsupervised learning / clustering
  Robot learning to navigate                        Reinforcement learning
  Face or object recognition                        Often deep learning
  Chatbot generating an answer                      Generative AI / LLM
  Predicting house prices                           Supervised ML regression
  Document question-answering using company files   RAG with an LLM
  Speech-to-text                                    Often deep learning

## 15. Common misconceptions

1.  **AI and ML are not identical.** ML is one approach within the
    broader field of AI.
2.  **All ML is not deep learning.** Decision trees and linear
    regression are ML methods but are not deep neural networks.
3.  **All AI is not Generative AI.** A rule-based system or a spam
    classifier may be AI without generating content.
4.  **A token is not always a word.** It may be a word, part of a word,
    punctuation, or another unit.
5.  **Token IDs are tokenizer-specific.** IDs from one tokenizer should
    not be decoded using an unrelated tokenizer.
6.  **An LLM can make mistakes.** Fluent output does not guarantee
    factual correctness.
7.  **Inference is not training.** Inference uses a model to produce an
    output; training updates model parameters.

## 16. Quick revision questions for the session

1.  What is Artificial Intelligence?
2.  How is Machine Learning different from traditional rule-based
    programming?
3.  What is the difference between supervised and unsupervised learning?
4.  What are agent, environment, action, state, and reward in
    reinforcement learning?
5.  What is Deep Learning?
6.  How is Deep Learning different from traditional Machine Learning?
7.  What is Generative AI?
8.  What is an LLM?
9.  What is a token?
10. What is the difference between tokenization and a tokenizer?
11. What is a token ID?
12. Why must the same tokenizer be used to decode token IDs?
13. What is the difference between training and inference?
14. What is an embedding?
15. What is the difference between fine-tuning and RAG?

## 17. One-minute summary

-   **AI:** The broad field of making computers perform tasks that
    normally require intelligence.
-   **ML:** A subset of AI where systems learn patterns from data.
-   **Supervised learning:** Learns from labelled examples.
-   **Unsupervised learning:** Finds patterns in unlabelled data.
-   **Reinforcement learning:** Learns actions through interaction and
    rewards.
-   **DL:** A subset of ML based on multi-layer neural networks.
-   **GenAI:** AI that creates new content such as text, images, audio,
    video, or code.
-   **LLM:** A large model designed to process and generate language.
-   **Token:** A unit of text or other input processed by a model.
-   **Tokenization:** Converting input into tokens.
-   **Tokenizer:** Software that performs tokenization and
    encoding/decoding.
-   **Token ID:** The integer identifier assigned to a token.
-   **Embedding:** A numerical vector representation used by a model.
-   **Training:** Learning or updating model parameters.
-   **Inference:** Using a trained model to generate a prediction or
    response.

------------------------------------------------------------------------

**Suggested teaching flow:** Start with AI and the AI → ML → DL
relationship, explain the three ML learning approaches with everyday
examples, introduce Generative AI and LLMs, and then demonstrate
tokenization live using the Python `tiktoken` examples.
