# Methodology and related work

## Current scoring contract

The original placement evaluator answers one narrow question: given an identified object, a rectangular target zone, and an explicit planar scene snapshot, is the object's point inside the target zone? The new V1 shape-sorting path parses a bounded color/shape instruction and checks target placement plus preservation of non-target object centers.

- All four zone edges are included.
- An object outside the zone is a scored failure.
- A missing object or target zone is invalid input and is excluded from the success/failure denominator.
- The parser supports only teal/orange circles, squares, and triangles, with placement in the matching pocket; open-ended language is not interpreted.
- Missing or ambiguous target identities, changed object sets/identities, or changed board geometry are invalid and excluded from the success/failure denominator.
- A target outside its pocket or a non-target moved beyond the explicit tolerance is a scored failure.
- The example uses synthetic coordinates. No real experiment or success rate is reported.

This scoring core is deterministic, but the repository does not yet provide a protected source of physical ground truth. A future evaluator must be isolated from policy edits and must report sensor limitations and any shared failure modes. See [the V1 task contract](shapes-v1.md).

## Research question

The working question is whether a low-cost, contained SO-101 cell can generate varied, reachable loose-object start states for semantic manipulation trials through environment-driven randomization. This is narrower than general scene switching and different from a policy that returns objects to prescribed positions. Recent work already demonstrates both robot-mediated free-object reset and tray-based switching among reproducible SO-101 scenes. A tray-based loose-object randomizer is only a candidate; its state diversity, reset reliability, containment, settling time, calibration stability, operator effort, and practical advantage would all need measurement. Free-object reset and automated scene switching are not new claims.

The initial controlled baseline should separate object selection from placement: begin with explicitly identified lightweight objects and fixed zones, then add language-conditioned selection and scene variation as separate, versioned capabilities. Freeze task definitions, eligible cases, retry limits, scoring rules, and held-out splits before comparing policies. Retain failed, aborted, recovered, and excluded trials with reasons.

## Related work reviewed on 2026-12-10

- [LeRobot](https://github.com/huggingface/lerobot) and its [SO-101 guide](https://huggingface.co/docs/lerobot/so101) provide an existing integration and data workflow for the target arm.
- [AutoEval (2025)](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2025/Archive/EECS-2025-42.pdf) evaluates real-world manipulation with learned reset and success-classification policies.
- [HALTER (2026)](https://arxiv.org/abs/2609.19413) plans long-horizon resets from learned atomic skills using a scene graph.
- [ENPIRE (2026)](https://arxiv.org/abs/2606.19980) and [REVOLVE (2026)](https://arxiv.org/abs/2609.14633) study automated real-world policy improvement loops with resets, verification, and failure feedback.
- [Sisyphus (2026)](https://arxiv.org/abs/2612.10240), submitted 2026-12-07, reports semantic robot-mediated reset of free objects and a real-robot reset benchmark on a 6-DoF YAM arm. Its scope makes a broad claim about autonomous free-object reset especially untenable; the benchmark uses a learned policy to restore objects to regions, while environment-driven randomization would be a different mechanism that still needs comparison.
- [ArmnetBench v0.1 (2026)](https://arxiv.org/abs/2607.24481) reports a multi-cell SO-101 policy benchmark; its paper describes human scoring of rollouts.
- [LeBox (2026)](https://arxiv.org/abs/2612.02474) proposes self-resetting, self-scoring, servo-actuated SO-101 task fixtures. The version reviewed describes hardware/software implementation and experiments as future work and states that the design does not reset free objects.
- [PrototypeBench (2026)](https://arxiv.org/abs/2612.13404), submitted 2026-12-08, reports reproducible 3D-printed task scenes, an SO-101, and automated three-axis tray switching (180/180 reported exchanges). Its paper explicitly distinguishes switching scenes from resetting objects within a scene; it therefore overlaps SemantiMill's reproducible-cell and scene-switching goals, while not claiming loose-object randomization.
- [The Grasp Reset Mechanism (2024)](https://arxiv.org/abs/2402.18650) is an earlier automated apparatus for repeatable grasp trials, with object placement/orientation control and trial data collection.
- [Autonomous Object Recovery in Manipulation Experiments (2015)](https://riss.ri.cmu.edu/wp-content/uploads/2015/12/Journal-RISS2015.pdf#page=65) describes a conveyor-and-ramp mechanical recovery approach for dropped objects, an earlier example of environment-side recovery.

## 3D object hypotheses and grasp planning reviewed on 2026-12-11

- [ZeroGrasp (CVPR 2025)](https://openaccess.thecvf.com/content/CVPR2025/papers/Iwase_ZeroGrasp_Zero-Shot_Shape_Reconstruction_Enabled_Robotic_Grasping_CVPR_2025_paper.pdf) jointly reconstructs object geometry and predicts 6D grasps from one RGB-D view, with real-robot evaluation. Its input is RGB-D; it does not establish plug-and-play compatibility with the SO-101 or the RobotEd task.
- [ShapeGrasp (2026 preprint)](https://arxiv.org/abs/2605.02347) combines single-view RGB-D shape completion, physics-based grasp planning, and iterative updates from tactile contact and gripper free-space. It reports real-robot evaluation with two gripper configurations. Its feedback hardware and setup are not present in the current SemantiMill model.
- [Gen2Sim (2023)](https://arxiv.org/abs/2310.18308) uses generative models to create simulation assets, task decompositions, and reward functions for simulation training. It supports a simulation-first asset-generation direction; it is not a real-robot connect-and-grasp system.
- [Web2Grasp (IROS 2026)](https://web2grasp.github.io/) reconstructs 3D human/object interactions from web images and uses them to train functional grasping models, with demonstrations on LEAP and Inspire hands. This is related to imagining useful object interactions, but those hands and experiments are not the SO-101 gripper.

The broad concept of inferring 3D object shape or affordances and using them to plan grasps is established research. A model generated from an image is a hypothesis: hidden surfaces may be wrong. The cited work uses depth, multiple feedback signals, large training sets, or different robot hardware; none demonstrates that an unmodified pipeline will work on this project's arm. SemantiMill's potential contribution must be a measured low-cost SO-101 implementation or comparison, not 3D generation or grasp prediction alone.

For the first physical task, the known circle/square/triangle training objects do not require open-world 3D generation. First measure those shapes, ground their poses in camera data, and prove supervised pick-and-place. Compare direct RGB-D grasp proposals with completed-geometry planning later. Preserve the difference between observed surfaces and inferred surfaces, represent uncertainty, check reach/collision in the robot model, and verify each grasp by visual lift or other available feedback before attempting broader object families.

The reset-related sources show that autonomous resets, policy iteration, SO-101 evaluation, and self-reset/self-scoring are active areas. Any contribution would need to be narrower than “autonomous reset,” “free-object reset,” or “automated scene switching.” Environment-driven loose-object randomization may be complementary, but its novelty and practical advantage are unverified. A fuller review of methods, released code, data, and later paper versions is required before making a contribution claim.

## Artifact update reviewed on 2026-12-11

- [ENPIRE's public repository](https://github.com/NVlabs/ENPIRE) is Apache-2.0 and includes a hardware-free example plus interfaces for reset, verification, budgeted rollout, and policy iteration. Generic agentic robot autoresearch is therefore an established system direction, not a SemantiMill contribution claim.
- [LeBox (2026)](https://arxiv.org/abs/2612.02474) releases parametric CAD for self-resetting, self-scoring, servo-actuated SO-101 task fixtures. Its v1 is a design paper: it explicitly leaves the physical prototype, host software, and experiments for later work, and states that its fixtures do not reset free objects.
- PrototypeBench's public [hardware repository](https://github.com/PBench-Team/PBench-Hardware) labels its CAD release CC-BY-4.0; its [simulation](https://github.com/PBench-Team/PBench-VLA-Sim) and [VLM evaluation code](https://github.com/PBench-Team/PBench-VLM) are Apache-2.0. The hardware docs describe magnetic object bases for tray transport; this establishes scene exchange, not a measured reset of loose object layouts within a scene. No files were reused.
- [ArmnetBench v0.1](https://armnet-dev.github.io/armnetbench-v0.1/) has a public [Apache-2.0 SO-101 dataset release](https://huggingface.co/datasets/armnet/armnetbench_v01_robometer). Its benchmark still uses human scoring and manual resets; the project site lists unrecorded randomized initial object positions as a limitation.
- The V1 software focuses on portable task setup and explicit scoring for the selected RobotEd shapes task. Any later environment-driven loose-object randomization experiment still needs a go/no-go review. Check Sisyphus release status, REVOLVE/RADAR implementations, and file-level reuse terms before making a research claim.

## Future reporting requirements

For physical evaluation, report task and split versions, object set, initial-state distribution, hardware/firmware/software, calibration, reset profile, all attempted and eligible trials, successes, failures, invalids, aborts, retries, interventions, safety stops, timing, and uncertainty where appropriate. Keep simulation, replay, and physical results separate. A trial scheduler or policy must not modify ground truth, thresholds, or the independent evaluator.
