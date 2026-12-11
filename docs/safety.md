# Safety boundaries

The current package is offline software. It has no hardware driver or command that moves an arm, camera, or environment mechanism. The read-only doctor enumerates possible serial-port names but never opens or pings a port. Its synthetic example must not be used as evidence that a physical setup is safe.

Before physical integration, the actual robot, workspace, controller, power, guards, independent emergency stop, communication-loss behavior, motion envelope, calibration, and recovery process need hardware-specific review and supervised validation. Research policies must not directly change safety limits or have unrestricted actuator access. No unattended physical run should begin without explicit authorization, an approved run budget, and a trusted stop path independent of the research process.
