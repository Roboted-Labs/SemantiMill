# Cup-task simulation media

Stills and a short video from the simulated language-conditioned cup task. All
frames are MuJoCo renders with camera perception; nothing was recorded from a
physical arm.

| File | What it shows |
| --- | --- |
| `overhead-seed330.png` | Overhead camera view of a randomised two-cup scene |
| `grasp-two-cups-seed20.png` | Wrist look just before grasping a blue square |
| `success-two-cups-seed20.png` | Same episode after a successful place |
| `grasp-orange-triangle-seed85.png` / `success-orange-triangle-seed85.png` | Grasp and success on an orange triangle |
| `success-teal-triangle-seed6.png` | Success on a teal triangle |
| `refusal-ambiguous-seed24.png` | Correct refusal: two teal circles match the instruction |
| `highlights.mp4` | Six captioned episodes in sequence (successes and one refusal) |

Regenerate with `python -m semantimill.sim_watch` (see [the simulation guide](../../simulation.md#watch-a-cup-task-episode)).
