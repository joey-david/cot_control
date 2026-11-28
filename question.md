### Initial question after the work during the internship

There is not sota for CoT segmentation.
It seems to be utility-dependent, though some MI peaks have been found.
Notably, CoT is rarely orderly, and has a strong tendency to become unreadable and exhibit logorrhea, esp in frontier models.
Would structuring and RLing CoT to fit human-intuitive thoughts help or harm models?
In what contexts? Why, and through which mechanisms? What does this reveal about CoT?

### Additional idea

-> Intersection of the chain of thoughts and agentic flows (which introduce real world feedback, which has been shown to be precisely what LLMs needed via tool calls) and how it updates and affects the (latent) evolution of chain of thought over long trajectories.

### First lit review

- RL causes CoT illegibility, which is instrumental to performance. "We show that models use illegible reasoning to reach correct answers (accuracy dropping by 53\% when forced to use only legible portions), yet find no correlation between legibility and performance when resampling"
- Part of the logorrhea is an optimizer artifact. GRPO has an optimization bias which artificially increases response length (especially for incorrect outputs)
- Length penalties look like a free lunch but aren't. At a 30% length target, accuracy stays near baseline, and wrong-answer hints still switch model answers about as often as before. However, monitor-detectable faithfulness drops on every evaluation set. A no-penalty control rules out RL itself as the cause, and random sentence deletion to matched lengths preserves more hint mentions than the compressed models do. So compression selectively removes the evidence a monitor would use.
  // this induces the idea: is length and compression about the length of the jump in-between tokens, which degeneration of the trajectory when you force compression? The model attempts latent jumps it can't reliably make and reasoning breaks down?
