/**
 * Browser-Side Edge CV Engine: 3D Head Pose Decomposition (SO(3) -> Euler)
 * & 21-Point Hand Skeleton Geometric Gesture Classifier.
 *
 * Powers real-time 30~60 FPS inference via MediaPipe Tasks Vision (WASM/WebGL).
 */

export interface Point3D {
  x: number
  y: number
  z: number
}

export interface HeadPoseMetrics {
  pitch: number // degrees (+ up / - down)
  yaw: number   // degrees (+ right / - left)
  roll: number  // degrees (tilt)
  leftEar: number
  rightEar: number
  avgEar: number
  mar: number
  isBlinking: boolean
}

export interface HandGestureMetrics {
  handedness: string
  gesture: string
  gestureZh: string
  pinchDistance: number
  extendedFingers: number
  indexAngleDeg: number
}

const dist2D = (a: Point3D, b: Point3D): number => Math.hypot(a.x - b.x, a.y - b.y)

/**
 * Decompose MediaPipe 4x4 column-major facial transformation matrix into
 * intrinsic Euler angles (Pitch, Yaw, Roll in degrees).
 */
export function decomposeHeadPoseMatrix(matrixData: number[]): { pitch: number; yaw: number; roll: number } {
  // Column-major 4x4 layout: element(row, col) = m[col * 4 + row]
  const r00 = matrixData[0]
  const r10 = matrixData[1]
  const r20 = matrixData[2]
  const r21 = matrixData[6]
  const r22 = matrixData[10]

  const sy = Math.sqrt(r00 * r00 + r10 * r10)
  const singular = sy < 1e-6

  let rx: number
  let ry: number
  let rz: number

  if (!singular) {
    rx = Math.atan2(r21, r22)
    ry = Math.atan2(-r20, sy)
    rz = Math.atan2(r10, r00)
  } else {
    rx = Math.atan2(-matrixData[9], matrixData[5])
    ry = Math.atan2(-r20, sy)
    rz = 0
  }

  const toDeg = 180 / Math.PI
  return {
    pitch: Number((rx * toDeg).toFixed(1)),
    yaw: Number((ry * toDeg).toFixed(1)),
    roll: Number((rz * toDeg).toFixed(1)),
  }
}

/**
 * Compute Eye Aspect Ratio (EAR) & Mouth Aspect Ratio (MAR) from 468 face landmarks.
 */
export function computeFaceBiometrics(
  landmarks: Point3D[],
  transformMatrix?: number[]
): HeadPoseMetrics {
  // Standard MediaPipe eye landmark indices
  const leftEar =
    (dist2D(landmarks[160], landmarks[144]) + dist2D(landmarks[158], landmarks[153])) /
    Math.max(2 * dist2D(landmarks[33], landmarks[133]), 1e-5)

  const rightEar =
    (dist2D(landmarks[385], landmarks[380]) + dist2D(landmarks[387], landmarks[373])) /
    Math.max(2 * dist2D(landmarks[362], landmarks[263]), 1e-5)

  const avgEar = Number(((leftEar + rightEar) / 2).toFixed(3))

  // Mouth openness ratio
  const mar = Number(
    (dist2D(landmarks[13], landmarks[14]) / Math.max(dist2D(landmarks[78], landmarks[308]), 1e-5)).toFixed(3)
  )

  let pitch = 0
  let yaw = 0
  let roll = 0

  if (transformMatrix && transformMatrix.length >= 16) {
    const euler = decomposeHeadPoseMatrix(transformMatrix)
    pitch = euler.pitch
    yaw = euler.yaw
    roll = euler.roll
  } else {
    // Lightweight geometric fallback from nose/eye/ear triangle
    const nose = landmarks[1]
    const leftEye = landmarks[33]
    const rightEye = landmarks[263]
    const eyeMidX = (leftEye.x + rightEye.x) / 2
    const eyeMidY = (leftEye.y + rightEye.y) / 2
    const eyeDist = Math.max(dist2D(leftEye, rightEye), 1e-4)
    yaw = Number((((nose.x - eyeMidX) / eyeDist) * 75).toFixed(1))
    pitch = Number((((eyeMidY - nose.y) / eyeDist + 0.35) * 65).toFixed(1))
    roll = Number(((Math.atan2(rightEye.y - leftEye.y, rightEye.x - leftEye.x) * 180) / Math.PI).toFixed(1))
  }

  return {
    pitch,
    yaw,
    roll,
    leftEar: Number(leftEar.toFixed(3)),
    rightEar: Number(rightEar.toFixed(3)),
    avgEar,
    mar,
    isBlinking: avgEar < 0.21,
  }
}

/**
 * Draw 3D spatial XYZ coordinate axes anchored on the nose tip using rotation matrix.
 */
export function drawHeadPoseAxes(
  ctx: CanvasRenderingContext2D,
  nose: Point3D,
  width: number,
  height: number,
  pose: { pitch: number; yaw: number; roll: number }
): void {
  const ox = nose.x * width
  const oy = nose.y * height
  const axisLen = Math.min(width, height) * 0.14

  const p = (pose.pitch * Math.PI) / 180
  const y = (-pose.yaw * Math.PI) / 180
  const r = (pose.roll * Math.PI) / 180

  const cx = Math.cos(p), sx = Math.sin(p)
  const cy = Math.cos(y), sy = Math.sin(y)
  const cz = Math.cos(r), sz = Math.sin(r)

  // X-axis (Red - Right), Y-axis (Green - Down), Z-axis (Cyan - Forward)
  const xEnd = { x: ox + axisLen * (cy * cz), y: oy + axisLen * (cy * sz) }
  const yEnd = { x: ox + axisLen * (sx * sy * cz - cx * sz), y: oy + axisLen * (sx * sy * sz + cx * cz) }
  const zEnd = { x: ox + axisLen * (cx * sy * cz + sx * sz), y: oy + axisLen * (cx * sy * sz - sx * cz) }

  const drawAxis = (end: { x: number; y: number }, color: string, label: string) => {
    ctx.beginPath()
    ctx.moveTo(ox, oy)
    ctx.lineTo(end.x, end.y)
    ctx.strokeStyle = color
    ctx.lineWidth = 3
    ctx.stroke()
    ctx.fillStyle = color
    ctx.font = '600 12px "JetBrains Mono", monospace'
    ctx.fillText(label, end.x + 4, end.y + 4)
  }

  drawAxis(xEnd, '#f43f5e', 'X')
  drawAxis(yEnd, '#22c55e', 'Y')
  drawAxis(zEnd, '#22d3ee', 'Z')
}

/**
 * Compute interior angle (degrees) at joint B given landmarks A-B-C.
 */
function jointAngleDeg(a: Point3D, b: Point3D, c: Point3D): number {
  const v1x = a.x - b.x
  const v1y = a.y - b.y
  const v2x = c.x - b.x
  const v2y = c.y - b.y
  const dot = v1x * v2x + v1y * v2y
  const denom = Math.max(Math.hypot(v1x, v1y) * Math.hypot(v2x, v2y), 1e-6)
  return (Math.acos(Math.max(-1, Math.min(1, dot / denom))) * 180) / Math.PI
}

/**
 * Geometric hand gesture recognizer from 21 hand landmarks.
 */
export function classifyHandGesture(landmarks: Point3D[], handedness: string): HandGestureMetrics {
  const wrist = landmarks[0]
  const palmSize = Math.max(dist2D(wrist, landmarks[9]), 1e-4)

  // Check extension via tip-to-wrist vs pip-to-wrist ratio
  const fingerExtended = (tipIdx: number, pipIdx: number): boolean =>
    dist2D(wrist, landmarks[tipIdx]) > dist2D(wrist, landmarks[pipIdx]) * 1.12

  const thumbExt = dist2D(landmarks[4], landmarks[17]) > dist2D(landmarks[3], landmarks[17]) * 1.12
  const indexExt = fingerExtended(8, 6)
  const middleExt = fingerExtended(12, 10)
  const ringExt = fingerExtended(16, 14)
  const pinkyExt = fingerExtended(20, 18)

  const extCount = [thumbExt, indexExt, middleExt, ringExt, pinkyExt].filter(Boolean).length
  const pinchDist = dist2D(landmarks[4], landmarks[8]) / palmSize
  const indexAngle = jointAngleDeg(landmarks[5], landmarks[6], landmarks[8])

  let gesture = 'CUSTOM'
  let gestureZh = '自定义手势'

  if (pinchDist < 0.28 && middleExt && ringExt && pinkyExt) {
    gesture = 'OK_SIGN'
    gestureZh = 'OK 手势'
  } else if (pinchDist < 0.24 && !middleExt && !ringExt) {
    gesture = 'PINCH'
    gestureZh = '双指捏合'
  } else if (extCount === 5) {
    gesture = 'OPEN_PALM'
    gestureZh = '张开手掌 (5)'
  } else if (extCount === 0) {
    gesture = 'FIST'
    gestureZh = '握拳 (0)'
  } else if (indexExt && middleExt && !ringExt && !pinkyExt) {
    gesture = 'VICTORY'
    gestureZh = '比耶 / 剪刀手 (2)'
  } else if (thumbExt && !indexExt && !middleExt && !ringExt && !pinkyExt) {
    gesture = 'THUMBS_UP'
    gestureZh = '点赞 👍'
  } else if (indexExt && !middleExt && !ringExt && !pinkyExt) {
    gesture = 'POINTING'
    gestureZh = '食指指向 (1)'
  } else {
    gesture = `FINGERS_${extCount}`
    gestureZh = `伸出 ${extCount} 指`
  }

  return {
    handedness,
    gesture,
    gestureZh,
    pinchDistance: Number(pinchDist.toFixed(2)),
    extendedFingers: extCount,
    indexAngleDeg: Number(indexAngle.toFixed(1)),
  }
}

export const HAND_CONNECTIONS: [number, number][] = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17],
]
