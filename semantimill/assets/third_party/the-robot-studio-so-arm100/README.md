# TheRobotStudio SO-101 wrist-camera mount

This directory contains the upstream SO-101 integrated wrist-camera mount STL used by the optional MuJoCo scene composer.

- Source file: [`Wrist_Cam_Mount_32x32_UVC_Module_SO101.stl`](https://github.com/TheRobotStudio/SO-ARM100/blob/d46109b20973f9086983669c5350331357aca0da/Optional/Wrist_Cam_Mount_32x32_UVC_Module/stl/Wrist_Cam_Mount_32x32_UVC_Module_SO101.stl)
- Source repository: [TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100)
- Source revision: `d46109b20973f9086983669c5350331357aca0da`
- License: Apache-2.0; the upstream license is included beside the STL.
- Upstream design and testing acknowledgements: Conor McGartholl and Philip Fung, as credited in the upstream camera-mount guide.

The STL is kept in its upstream ASCII format. The MuJoCo scene composer converts it to a temporary binary STL at runtime because MuJoCo's mesh loader expects binary STL. It preserves the source triangle coordinates and normals and writes no converted asset into the repository.

RobotEd's accessory uses this integrated 32 × 32 mm mount design. RobotEd sells the printed mount; a compatible USB camera module is separate. SemantiMill's visible module thickness, lens, camera pose, and field of view are provisional placeholders until a specific module is selected and measured.
