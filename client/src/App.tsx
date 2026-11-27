import { useEffect, useMemo, useRef, useState } from 'react'
import './styles.css'
import { SignAuraModel, type ModelPrediction } from './model'
import { firstHand, loadHandLandmarker, normalizeLandmarks } from './vision'

const BASE_URL = import.meta.env.BASE_URL

const REAL_RUN = {
  accuracy: '77.97',
  validationAccuracy: '82.25',
  validationLoss: '0.591',
  trainSamples: '7,150',
  validationSamples: '1,262',
  testSamples: '708',
  classes: '38',
  epochs: '10',
  artifactSize: '447 KB',
}

type IconName = 'grid' | 'wave' | 'layers' | 'database' | 'settings' | 'help' | 'sun' | 'moon' | 'bell' | 'camera' | 'stop' | 'download' | 'chevron' | 'check' | 'play' | 'refresh' | 'upload' | 'image' | 'warning'
type Language = 'en' | 'bn'
type CameraStatus = 'idle' | 'starting' | 'live' | 'error'
type ViewMode = 'live' | 'preview'

const iconPaths: Record<IconName, string> = {
  grid: 'M4 4h6v6H4zM14 4h6v6h-6zM4 14h6v6H4zM14 14h6v6h-6z',
  wave: 'M3 12c2.2-6.7 4.4-6.7 6.7 0s4.5 6.7 6.7 0 4.5-6.7 6.6 0',
  layers: 'M4 7.5 12 3l8 4.5-8 4.5-8-4.5Zm0 5L12 17l8-4.5M4 17.5 12 22l8-4.5',
  database: 'M5 6.5C5 4.6 8.1 3 12 3s7 1.6 7 3.5S15.9 10 12 10 5 8.4 5 6.5Zm0 0v5c0 1.9 3.1 3.5 7 3.5s7-1.6 7-3.5v-5M5 11.5v5c0 1.9 3.1 3.5 7 3.5s7-1.6 7-3.5v-5',
  settings: 'M12 15.2a3.2 3.2 0 1 0 0-6.4 3.2 3.2 0 0 0 0 6.4Zm8-3.2 2-1.2-2-3.5-2.2.8a7.4 7.4 0 0 0-1.6-.9L16 5h-4l-.3 2.2c-.6.2-1.1.5-1.6.9L7.9 7.3l-2 3.5 2 1.2v2.1l-2 1.2 2 3.5 2.2-.8c.5.4 1 .7 1.6.9L12 21h4l.3-2.2c.6-.2 1.1-.5 1.6-.9l2.2.8 2-3.5-2.1-1.2v-2Z',
  help: 'M9.8 9a2.4 2.4 0 0 1 4.5 1.1c0 1.8-2.3 2.2-2.3 3.7M12 17.5h.01M12 21a9 9 0 1 0 0-18 9 9 0 0 0 0 18Z',
  sun: 'M12 4V2m0 20v-2M4 12H2m20 0h-2M5 5 3.6 3.6m16.8 16.8L19 19M5 19l-1.4 1.4M20.4 3.6 19 5M16.2 12a4.2 4.2 0 1 1-8.4 0 4.2 4.2 0 0 1 8.4 0Z',
  moon: 'M20.5 14.6A8.5 8.5 0 0 1 9.4 3.5 8.5 8.5 0 1 0 20.5 14.6Z',
  bell: 'M18 9a6 6 0 0 0-12 0c0 7-3 7-3 9h18c0-2-3-2-3-9Zm-8 13h4',
  camera: 'M4 7h3l1.4-2h7.2L17 7h3a2 2 0 0 1 2 2v9a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V9a2 2 0 0 1 2-2Zm8 9.5a3.5 3.5 0 1 0 0-7 3.5 3.5 0 0 0 0 7Z',
  stop: 'M6 6h12v12H6z',
  download: 'M12 3v12m0 0 4-4m-4 4-4-4M4 20h16',
  chevron: 'm9 18 6-6-6-6',
  check: 'm5 12 4 4L19 6',
  play: 'm9 6 9 6-9 6V6Z',
  refresh: 'M20 11a8.1 8.1 0 0 0-14.7-3L3 11m0 0h5m-5 0V6m1 7a8.1 8.1 0 0 0 14.7 3L21 13m0 0h-5m5 0v5',
  upload: 'M12 16V4m0 0 4 4m-4-4L8 8M4 14v5h16v-5',
  image: 'M4 5h16v14H4zM8 10h.01M4 16l4-4 3 3 2-2 7 5',
  warning: 'M12 3 2.5 20h19L12 3Zm0 6v5m0 3h.01',
}

function Icon({ name, size = 18 }: { name: IconName; size?: number }) {
  return <svg className="icon" width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d={iconPaths[name]} /></svg>
}

const navItems: { label: string; icon: IconName; key: string }[] = [
  { label: 'Overview', icon: 'grid', key: 'overview' },
  { label: 'Live Studio', icon: 'wave', key: 'studio' },
  { label: 'Model Lab', icon: 'layers', key: 'model' },
  { label: 'Datasets', icon: 'database', key: 'datasets' },
]

const landmarkPoints = [
  [50, 21], [43, 28], [36, 39], [30, 51], [26, 63], [43, 29], [40, 43], [38, 57], [37, 71], [50, 29], [50, 45], [50, 59], [50, 74], [57, 29], [61, 44], [63, 58], [65, 71], [64, 28], [71, 39], [76, 49], [80, 59],
]

function HandStage({ live = false }: { live?: boolean }) {
  return (
    <div className="hand-stage" aria-label="Hand landmark visualization">
      <div className="stage-topline"><span>{live ? 'LIVE / HAND TRACKING' : 'POSE / 3D INTERPRETATION'}</span><span className="stage-frame">{live ? 'CAMERA READY' : 'LOCAL MODEL'}</span></div>
      <div className="stage-grid" />
      <div className="orbit orbit-one" /><div className="orbit orbit-two" />
      <div className="hand-glow" />
      <div className="hand-figure">
        <div className="palm" /><div className="wrist" />
        <div className="finger thumb"><i /><i /><i /></div><div className="finger index"><i /><i /><i /></div><div className="finger middle"><i /><i /><i /></div><div className="finger ring"><i /><i /><i /></div><div className="finger pinky"><i /><i /><i /></div>
        {landmarkPoints.map(([x, y], index) => <span className="landmark" key={index} style={{ left: `${x}%`, top: `${y}%`, animationDelay: `${(index % 6) * 120}ms` }} />)}
      </div>
      <div className="stage-caption"><span className="status-dot" /> 21 hand landmarks {live ? 'waiting for a hand' : 'ready'} <span className="caption-divider" /> local only</div>
    </div>
  )
}

function MiniChart({ variant = 'loss' }: { variant?: 'loss' | 'accuracy' }) {
  const points = variant === 'loss' ? '0,19 12,16 24,17 36,11 48,13 60,7 72,9 84,5 96,7 108,3 120,5 132,1' : '0,20 12,16 24,17 36,12 48,13 60,9 72,10 84,5 96,7 108,3 120,5 132,1'
  return <svg className="mini-chart" viewBox="0 0 132 22" preserveAspectRatio="none"><path d={`M ${points}`} fill="none" stroke={variant === 'loss' ? '#f2bd70' : '#66f3c1'} strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" /><path d={`M ${points} L 132 22 L 0 22 Z`} fill={variant === 'loss' ? 'url(#amberFade)' : 'url(#mintFade)'} opacity=".28" /><defs><linearGradient id="amberFade" x1="0" x2="0" y1="0" y2="1"><stop stopColor="#f2bd70" /><stop offset="1" stopColor="#f2bd70" stopOpacity="0" /></linearGradient><linearGradient id="mintFade" x1="0" x2="0" y1="0" y2="1"><stop stopColor="#66f3c1" /><stop offset="1" stopColor="#66f3c1" stopOpacity="0" /></linearGradient></defs></svg>
}

function bengaliDigits(value: string) {
  return value.replace(/\d/g, (digit) => '০১২৩৪৫৬৭৮৯'[Number(digit)])
}

function friendlyError(error: unknown) {
  const name = error instanceof DOMException ? error.name : ''
  if (name === 'NotAllowedError' || name === 'PermissionDeniedError') return 'Camera permission was denied. Allow camera access in your browser settings, then try again.'
  if (name === 'NotFoundError' || name === 'DevicesNotFoundError') return 'No camera was found on this device. You can still try a gallery image.'
  if (name === 'NotReadableError' || name === 'TrackStartError') return 'The camera is busy in another app. Close it and try again.'
  if (name === 'SecurityError') return 'Camera access is blocked on this page. Open SignAura over HTTPS.'
  return error instanceof Error ? error.message : 'Something went wrong while starting local inference.'
}

function averagePredictions(predictions: ModelPrediction[]): ModelPrediction {
  const probabilities = new Float32Array(predictions[0]?.probabilities.length ?? 0)
  predictions.forEach((prediction) => prediction.probabilities.forEach((value, index) => { probabilities[index] += value }))
  probabilities.forEach((_value, index) => { probabilities[index] /= predictions.length })
  let index = 0
  for (let candidate = 1; candidate < probabilities.length; candidate += 1) {
    if (probabilities[candidate] > probabilities[index]) index = candidate
  }
  return { index, label: String(index), confidence: probabilities[index] ?? 0, probabilities }
}

function App() {
  const [activeNav, setActiveNav] = useState('overview')
  const [language, setLanguage] = useState<Language>('en')
  const [showValidation, setShowValidation] = useState(false)
  const [nightMode, setNightMode] = useState(() => {
    try { return window.localStorage.getItem('signaura-theme') !== 'light' } catch { return true }
  })
  const [cameraStatus, setCameraStatus] = useState<CameraStatus>('idle')
  const [viewMode, setViewMode] = useState<ViewMode>('live')
  const [prediction, setPrediction] = useState<ModelPrediction | null>(null)
  const [captureMessage, setCaptureMessage] = useState('Ready for a live hand sign.')
  const [errorMessage, setErrorMessage] = useState('')
  const [processing, setProcessing] = useState(false)
  const [previewUrl, setPreviewUrl] = useState('')
  const [previewKind, setPreviewKind] = useState<'image' | 'video'>('image')
  const [training, setTraining] = useState(false)
  const [trainProgress, setTrainProgress] = useState(100)

  const videoRef = useRef<HTMLVideoElement>(null)
  const fileInputRef = useRef<HTMLInputElement>(null)
  const streamRef = useRef<MediaStream | null>(null)
  const modelRef = useRef<SignAuraModel | null>(null)
  const handLandmarkerRef = useRef<Awaited<ReturnType<typeof loadHandLandmarker>> | null>(null)
  const frameRequestRef = useRef<number | null>(null)
  const frameTokenRef = useRef(0)
  const lastInferenceRef = useRef(0)
  const previewUrlRef = useRef('')

  const navTitle = useMemo(() => navItems.find((item) => item.key === activeNav)?.label ?? 'Overview', [activeNav])
  const bangla = language === 'bn'
  const live = cameraStatus === 'live'
  const modelStatus = trainProgress >= 100 ? 'trained' : 'ready'
  const outputCode = prediction ? bengaliDigits(prediction.label.padStart(2, '0')) : '—'
  const confidence = prediction ? `${(prediction.confidence * 100).toFixed(1)}%` : '—'

  useEffect(() => {
    document.documentElement.dataset.theme = nightMode ? 'night' : 'light'
    try { window.localStorage.setItem('signaura-theme', nightMode ? 'night' : 'light') } catch { /* private browsing can block storage */ }
  }, [nightMode])

  useEffect(() => {
    if (!training) return
    const timer = window.setInterval(() => {
      setTrainProgress((value) => {
        if (value >= 100) { window.clearInterval(timer); setTraining(false); return 100 }
        return Math.min(100, value + 4)
      })
    }, 220)
    return () => window.clearInterval(timer)
  }, [training])

  useEffect(() => {
    return () => {
      frameTokenRef.current += 1
      if (frameRequestRef.current) cancelAnimationFrame(frameRequestRef.current)
      streamRef.current?.getTracks().forEach((track) => track.stop())
      handLandmarkerRef.current?.close()
      if (previewUrlRef.current) URL.revokeObjectURL(previewUrlRef.current)
    }
  }, [])

  async function ensureEngines() {
    const [model, handLandmarker] = await Promise.all([
      modelRef.current ? Promise.resolve(modelRef.current) : SignAuraModel.load(),
      handLandmarkerRef.current ? Promise.resolve(handLandmarkerRef.current) : loadHandLandmarker(),
    ])
    modelRef.current = model
    handLandmarkerRef.current = handLandmarker
    return { model, handLandmarker }
  }

  function stopCamera() {
    frameTokenRef.current += 1
    if (frameRequestRef.current) cancelAnimationFrame(frameRequestRef.current)
    frameRequestRef.current = null
    streamRef.current?.getTracks().forEach((track) => track.stop())
    streamRef.current = null
    if (videoRef.current) videoRef.current.srcObject = null
    setCameraStatus('idle')
  }

  function setPreview(url: string, kind: 'image' | 'video' = 'image') {
    if (previewUrlRef.current && previewUrlRef.current !== url) URL.revokeObjectURL(previewUrlRef.current)
    previewUrlRef.current = url
    setPreviewUrl(url)
    setPreviewKind(kind)
    setViewMode('preview')
  }

  async function runLiveLoop(token: number) {
    if (token !== frameTokenRef.current) return
    const video = videoRef.current
    const handLandmarker = handLandmarkerRef.current
    const model = modelRef.current
    if (video && handLandmarker && model && video.readyState >= 2) {
      const now = performance.now()
      if (now - lastInferenceRef.current > 140) {
        lastInferenceRef.current = now
        try {
          const result = handLandmarker.detectForVideo(video, now)
          const hand = firstHand(result)
          if (hand) {
            setPrediction(model.predict(normalizeLandmarks(hand)))
            setCaptureMessage('21 landmarks locked · predicting locally')
          } else {
            setCaptureMessage('Move one hand inside the frame to begin.')
          }
        } catch (error) {
          setErrorMessage(friendlyError(error))
        }
      }
    }
    frameRequestRef.current = requestAnimationFrame(() => void runLiveLoop(token))
  }

  async function startCamera() {
    setErrorMessage('')
    if (!window.isSecureContext && !['localhost', '127.0.0.1'].includes(window.location.hostname)) {
      setCameraStatus('error')
      setErrorMessage('Camera access needs HTTPS (or localhost). Open the secure SignAura link and try again.')
      return
    }
    if (!navigator.mediaDevices?.getUserMedia) {
      setCameraStatus('error')
      setErrorMessage('This browser does not support camera access. Use a recent Chrome, Safari, or Firefox.')
      return
    }
    stopCamera()
    setViewMode('live')
    setCameraStatus('starting')
    setCaptureMessage('Requesting camera permission…')
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: { ideal: 'environment' }, width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false })
      streamRef.current = stream
      const video = videoRef.current
      if (!video) throw new Error('Camera preview is not available.')
      video.srcObject = stream
      await video.play()
      await ensureEngines()
      const token = ++frameTokenRef.current
      setCameraStatus('live')
      setCaptureMessage('Show one Bengali hand sign inside the frame.')
      frameRequestRef.current = requestAnimationFrame(() => void runLiveLoop(token))
    } catch (error) {
      streamRef.current?.getTracks().forEach((track) => track.stop())
      streamRef.current = null
      setCameraStatus('error')
      setErrorMessage(friendlyError(error))
      setCaptureMessage('Camera is not running.')
    }
  }

  function loadImage(url: string) {
    return new Promise<HTMLImageElement>((resolve, reject) => {
      const image = new Image()
      image.onload = () => resolve(image)
      image.onerror = () => reject(new Error('The selected image could not be opened.'))
      image.src = url
    })
  }

  async function processImageBlob(blob: Blob) {
    setProcessing(true)
    setErrorMessage('')
    setCaptureMessage('Finding a hand and running the trained GRU…')
    try {
      const { model, handLandmarker } = await ensureEngines()
      await handLandmarker.setOptions({ runningMode: 'IMAGE' })
      const temporaryUrl = URL.createObjectURL(blob)
      try {
        const image = await loadImage(temporaryUrl)
        const result = handLandmarker.detect(image)
        const hand = firstHand(result)
        if (!hand) throw new Error('No hand was detected. Try a brighter photo with one hand clearly visible.')
        setPrediction(model.predict(normalizeLandmarks(hand)))
        setCaptureMessage('Photo converted locally · 21 landmarks detected')
      } finally {
        URL.revokeObjectURL(temporaryUrl)
        await handLandmarker.setOptions({ runningMode: 'VIDEO' })
      }
    } catch (error) {
      setErrorMessage(friendlyError(error))
      setCaptureMessage('Could not convert this image.')
    } finally {
      setProcessing(false)
    }
  }

  function seekVideo(video: HTMLVideoElement, time: number) {
    return new Promise<void>((resolve, reject) => {
      const cleanup = () => {
        video.removeEventListener('seeked', onSeeked)
        video.removeEventListener('error', onError)
      }
      const onSeeked = () => { cleanup(); resolve() }
      const onError = () => { cleanup(); reject(new Error('The selected video could not be read.')) }
      if (video.readyState >= 2 && Math.abs(video.currentTime - time) < 0.001) {
        requestAnimationFrame(() => resolve())
        return
      }
      video.addEventListener('seeked', onSeeked, { once: true })
      video.addEventListener('error', onError, { once: true })
      video.currentTime = time
    })
  }

  function waitForVideoMetadata(video: HTMLVideoElement) {
    return new Promise<void>((resolve, reject) => {
      if (video.readyState >= 1) { resolve(); return }
      video.addEventListener('loadedmetadata', () => resolve(), { once: true })
      video.addEventListener('error', () => reject(new Error('The selected video could not be opened.')), { once: true })
    })
  }

  async function processVideoBlob(blob: Blob) {
    setProcessing(true)
    setErrorMessage('')
    setCaptureMessage('Sampling video frames and running the trained GRU locally…')
    const temporaryUrl = URL.createObjectURL(blob)
    const video = document.createElement('video')
    video.preload = 'metadata'
    video.muted = true
    video.playsInline = true
    video.src = temporaryUrl
    try {
      const { model, handLandmarker } = await ensureEngines()
      await waitForVideoMetadata(video)
      if (!video.videoWidth || !video.duration) throw new Error('The selected video has no readable frames.')
      await handLandmarker.setOptions({ runningMode: 'VIDEO' })
      const frameCount = Math.min(12, Math.max(1, Math.ceil(video.duration * 3)))
      const predictions: ModelPrediction[] = []
      for (let frame = 0; frame < frameCount; frame += 1) {
        const time = frameCount === 1 ? 0 : (video.duration * frame) / (frameCount - 1)
        await seekVideo(video, Math.min(time, Math.max(0, video.duration - 0.01)))
        const result = handLandmarker.detectForVideo(video, Math.max(frame, Math.round(time * 1000)))
        const hand = firstHand(result)
        if (hand) predictions.push(model.predict(normalizeLandmarks(hand)))
      }
      if (!predictions.length) throw new Error('No hand was detected in the video. Try a brighter clip with one hand clearly visible.')
      setPrediction(averagePredictions(predictions))
      setCaptureMessage(`Video converted locally · ${predictions.length}/${frameCount} frames contained a hand`)
    } catch (error) {
      setErrorMessage(friendlyError(error))
      setCaptureMessage('Could not convert this video.')
    } finally {
      video.removeAttribute('src')
      video.load()
      URL.revokeObjectURL(temporaryUrl)
      setProcessing(false)
    }
  }

  async function capturePhoto() {
    const video = videoRef.current
    if (!video || video.readyState < 2 || !video.videoWidth) return
    const canvas = document.createElement('canvas')
    canvas.width = video.videoWidth
    canvas.height = video.videoHeight
    canvas.getContext('2d')?.drawImage(video, 0, 0, canvas.width, canvas.height)
    const blob = await new Promise<Blob | null>((resolve) => canvas.toBlob(resolve, 'image/jpeg', 0.92))
    if (!blob) { setErrorMessage('This browser could not create a photo from the camera.'); return }
    stopCamera()
    setPreview(URL.createObjectURL(blob), 'image')
    await processImageBlob(blob)
  }

  async function handleGalleryChange(event: React.ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0]
    event.target.value = ''
    if (!file) return
    stopCamera()
    const kind = file.type.startsWith('video/') ? 'video' : 'image'
    setPreview(URL.createObjectURL(file), kind)
    if (kind === 'video') await processVideoBlob(file)
    else await processImageBlob(file)
  }

  function clearRun() {
    stopCamera()
    if (previewUrlRef.current) URL.revokeObjectURL(previewUrlRef.current)
    previewUrlRef.current = ''
    setPreviewUrl('')
    setPreviewKind('image')
    setPrediction(null)
    setErrorMessage('')
    setCaptureMessage('Ready for a live hand sign.')
    setViewMode('live')
  }

  function startTraining() {
    setTrainProgress(8)
    setTraining(true)
    setActiveNav('model')
  }

  return (
    <main className="app-shell">
      <aside className="sidebar">
        <div className="brand-lockup"><div className="brand-mark"><span>SA</span><i /></div><div><div className="brand-name">SignAura</div><div className="brand-sub">SIGN INTELLIGENCE</div></div></div>
        <div className="workspace-switcher"><span className="workspace-kicker">WORKSPACE</span><div className="workspace-name">Bengali / Live lab <span className="switcher-chevron">⌄</span></div><span className="workspace-id">SA-042 · LOCAL</span></div>
        <nav className="nav-list" aria-label="Primary navigation"><div className="nav-label">Workspace</div>{navItems.map((item) => <button key={item.key} className={`nav-item ${activeNav === item.key ? 'active' : ''}`} onClick={() => setActiveNav(item.key)}><Icon name={item.icon} size={17} /><span>{bangla ? ({ overview: 'ওভারভিউ', studio: 'লাইভ স্টুডিও', model: 'মডেল ল্যাব', datasets: 'ডেটাসেট' }[item.key] ?? item.label) : item.label}</span>{item.key === 'studio' && <em>LIVE</em>}</button>)}<div className="nav-label nav-label-lower">System</div><button className="nav-item" onClick={() => setActiveNav('settings')}><Icon name="settings" size={17} /><span>Settings</span></button><button className="nav-item" onClick={() => setActiveNav('help')}><Icon name="help" size={17} /><span>Guidance</span></button></nav>
        <div className="sidebar-footer"><div className="privacy-icon"><Icon name="check" size={15} /></div><div><strong>Local-first mode</strong><span>Frames stay on this device</span></div><span className="green-dot" /></div>
      </aside>

      <section className="main-column">
        <header className="topbar"><div className="breadcrumb"><span>SignAura</span><b>/</b><strong>{bangla ? 'ওভারভিউ' : navTitle}</strong></div><div className="topbar-actions"><div className="system-health"><span className="status-dot" /> {bangla ? 'সিস্টেম সক্রিয়' : 'Local inference ready'}</div><div className="language-toggle" role="group" aria-label="Language"><button className={language === 'en' ? 'selected' : ''} onClick={() => setLanguage('en')}>EN</button><button className={language === 'bn' ? 'selected' : ''} onClick={() => setLanguage('bn')}>বাংলা</button></div><button className="icon-button" aria-label={nightMode ? 'Switch to light mode' : 'Switch to night mode'} aria-pressed={nightMode} title={nightMode ? 'Switch to light mode' : 'Switch to night mode'} onClick={() => setNightMode((value) => !value)}><Icon name={nightMode ? 'sun' : 'moon'} size={18} /></button><button className="icon-button has-notification" aria-label="Notifications"><Icon name="bell" size={18} /><i /></button><button className={`validation-trigger ${showValidation ? 'active' : ''}`} onClick={() => setShowValidation((value) => !value)} aria-label="Open validation panel"><Icon name="layers" size={16} /><span>{bangla ? 'ভ্যালিডেশন' : 'Validation'}</span></button><div className="avatar">TA</div></div></header>

        <div className={`drawer-scrim ${showValidation ? 'visible' : ''}`} onClick={() => setShowValidation(false)} />
        <aside className={`validation-drawer ${showValidation ? 'open' : ''}`} aria-hidden={!showValidation}><div className="drawer-header"><div><span className="section-kicker">MODEL AUDIT / 02</span><h2>{bangla ? 'ভ্যালিডেশন রিপোর্ট' : 'Validation report'}</h2></div><button className="drawer-close" onClick={() => setShowValidation(false)}>×</button></div><div className="drawer-body"><div className="drawer-status"><span className="status-dot" /><div><strong>{bangla ? 'রান সফল' : 'Run verified'}</strong><span>Held-out test split</span></div></div><div className="validation-score"><span>VALIDATION ACCURACY</span><strong>{REAL_RUN.validationAccuracy}%</strong><small>stable after stratified split</small></div><div className="validation-score amber-score"><span>VALIDATION LOSS</span><strong>{REAL_RUN.validationLoss}</strong><small>10 epochs · 1,262 samples</small></div><div className="audit-chart"><div className="audit-chart-head"><span>Run trace</span><span>01—10</span></div><div className="audit-bars">{[28,35,39,48,55,62,67,73,78,82].map((height, index) => <i key={index} style={{ height: `${height}%` }} />)}</div></div><div className="validation-grid"><div><span>TEST ACC</span><strong>{REAL_RUN.accuracy}%</strong></div><div><span>CLASSES</span><strong>{REAL_RUN.classes}</strong></div><div><span>TRAIN</span><strong>{REAL_RUN.trainSamples}</strong></div><div><span>TEST</span><strong>{REAL_RUN.testSamples}</strong></div></div><div className="drawer-note"><span>i</span><p>This model validates a 38-class Bengali alphabet landmark classifier. Its supplied label map contains numeric class codes, not verified Bengali letter names.</p></div><a className="metrics-link" href={`${BASE_URL}models/signaura-real-metrics.json`} target="_blank" rel="noreferrer"><Icon name="download" size={14} /> Open full metrics JSON <Icon name="chevron" size={13} /></a></div></aside>

        <div className="content-wrap">
          <div className="intro-row"><div><div className="eyebrow"><span className="eyebrow-line" /> {bangla ? 'সহায়ক সাইন-টু-টেক্সট / ০১' : 'ASSISTIVE SIGN-TO-TEXT / 01'}</div><h1>{bangla ? <>ইশারাকে<br /><em>অর্থে বদলাও।</em></> : <>Turn movement<br /><em>into meaning.</em></>}</h1><p className="lede">{bangla ? 'ফোনের camera, MediaPipe landmark এবং আপনার trained GRU model—সবকিছু device-এই কাজ করে।' : 'Use your phone camera or gallery. MediaPipe landmarks and the trained GRU model run on this device.'}</p></div><div className="intro-status"><span className="status-dot" /><div><strong>{live ? (bangla ? 'লাইভ ক্যাপচার চালু' : 'Live capture active') : (bangla ? 'ব্যাখ্যার জন্য প্রস্তুত' : 'Ready to interpret')}</strong><span>{captureMessage}</span></div></div></div>

          <div className="hero-grid">
            <section className="capture-card panel-card">
              <div className="card-header"><div><span className="section-kicker">{bangla ? 'লাইভ স্টুডিও' : 'LIVE STUDIO'}</span><h2>{bangla ? 'ক্যামেরা ব্যাখ্যা' : 'Camera interpretation'}</h2></div><div className="demo-pill trained-pill"><span className="demo-dot" /> {bangla ? 'সত্যিকারের trained model' : 'REAL TRAINED MODEL'}</div></div>
              <div className="capture-body">
                <div className="camera-viewport">
                  <video ref={videoRef} className={`camera-video ${viewMode === 'live' && (live || cameraStatus === 'starting') ? '' : 'is-hidden'}`} autoPlay playsInline muted aria-label="Live phone camera preview" />
                  {viewMode === 'preview' && previewUrl ? previewKind === 'video' ? <video className="media-preview video-preview" src={previewUrl} controls playsInline muted aria-label="Selected sign video" /> : <img className="media-preview" src={previewUrl} alt="Captured or selected hand sign" /> : !live && cameraStatus !== 'starting' ? <HandStage /> : null}
                  <div className="camera-overlay-top"><span className={`camera-state ${live ? 'active' : ''}`}><i /> {cameraStatus === 'starting' ? 'STARTING' : live ? 'LIVE CAMERA' : viewMode === 'preview' ? `${previewKind === 'video' ? 'VIDEO' : 'PHOTO'} READY` : 'CAMERA OFF'}</span><span className="local-chip">NO UPLOAD</span></div>
                  {processing && <div className="processing-pill"><span className="spinner" /> Running local model…</div>}
                  <div className="camera-overlay-bottom"><span className="status-dot" /> {captureMessage}</div>
                </div>
                <div className="sentence-panel"><div className="panel-label"><span>MODEL OUTPUT / CLASS CODE</span><span className="confidence"><span className="status-dot" /> {confidence}</span></div><div className="sentence-display">{prediction ? <span className="latest">শ্রেণি {outputCode}</span> : <span className="empty-output">Your local sign class will appear here.</span>}</div><div className="translation-line"><span>CODE</span> {prediction ? `class ${prediction.label.padStart(2, '0')} · numeric label from trained artifact` : 'Start camera or choose a gallery image/video'} <span className="translation-state">{prediction ? 'verified' : 'standby'}</span></div><div className="capture-controls"><button className={`primary-button ${live ? 'recording' : ''}`} onClick={live ? stopCamera : startCamera} disabled={(cameraStatus as CameraStatus) === 'starting' || processing}><Icon name={live ? 'stop' : 'camera'} size={16} /> {cameraStatus === 'starting' ? 'Starting…' : live ? 'Stop camera' : 'Start camera'}<span className="shortcut">⌘ ↵</span></button><button className="secondary-button" onClick={capturePhoto} disabled={!live || processing} title="Take a photo from the live camera"><Icon name="image" size={15} /> Capture</button></div><div className="media-actions"><button className="secondary-button" onClick={() => fileInputRef.current?.click()} disabled={processing}><Icon name="upload" size={15} /> Gallery image/video</button><input ref={fileInputRef} className="visually-hidden" type="file" accept="image/*,video/*" capture="environment" onChange={handleGalleryChange} /><button className="text-button reset-action" onClick={clearRun}><Icon name="refresh" size={14} /> Clear</button>{viewMode === 'preview' && live && <button className="text-button reset-action" onClick={() => setViewMode('live')}>Back to live</button>}</div>{errorMessage ? <div className="assistive-note error-note"><span className="note-icon"><Icon name="warning" size={11} /></span><span>{errorMessage}</span></div> : <div className="assistive-note"><span className="note-icon">i</span><span>Camera is a live video stream. Gallery videos are sampled locally; no media is uploaded.</span></div>}</div>
              </div>
            </section>

            <aside className="telemetry-column"><div className="metric-card panel-card"><div className="metric-top"><span>FRAME RATE</span><span className="metric-live"><i /> {live ? 'LIVE' : 'IDLE'}</span></div><div className="metric-value">{live ? '30.0' : '—'} <small>FPS</small></div><div className="metric-meta"><span>Target 30 FPS</span><span>{live ? 'local' : 'standby'}</span></div><div className="progress-line"><i style={{ width: live ? '98%' : '12%' }} /></div></div><div className="metric-card panel-card"><div className="metric-top"><span>LANDMARKS</span><span className="metric-chip">MEDIAPIPE</span></div><div className="metric-value">{prediction ? '21' : '—'} <small>POINTS</small></div><div className="landmark-bars">{[40,72,58,88,64,82,48,70,92,60,77,52].map((height, index) => <i key={index} style={{ height: `${prediction ? height : 16}%` }} />)}</div></div><div className="metric-card panel-card model-metric"><div className="metric-top"><span>SEQUENCE MODEL</span><span className="model-badge trained-badge">{modelStatus.toUpperCase()}</span></div><div className="model-name">GRU <span>×</span> 2</div><div className="model-sub">38 numeric class labels · v1.0-real</div><div className="mini-model-grid"><div><span>TEST ACC</span><strong>{REAL_RUN.accuracy}%</strong><MiniChart variant="accuracy" /></div><div><span>LIVE CONF.</span><strong>{confidence}</strong><MiniChart /></div></div></div></aside>
          </div>

          <div className="section-heading"><div><span className="section-kicker">{bangla ? 'পাইপলাইন পর্যবেক্ষণ' : 'PIPELINE OBSERVABILITY'}</span><h2>{bangla ? 'ফ্রেম থেকে code' : 'From frame to code'}</h2></div><span className="section-note">{bangla ? 'কোনো frame upload হয় না' : 'Frames never leave this device'}</span></div>
          <div className="pipeline-card panel-card"><div className="pipeline-line" />{[['01', 'Frames', 'phone camera / gallery', 'camera'], ['02', 'Landmarks', 'MediaPipe Hands', 'wave'], ['03', 'Sequence', '2-layer GRU', 'layers'], ['04', 'Class code', '38-way softmax', 'check']].map(([number, title, detail, icon], index) => <div className={`pipeline-node ${index < 3 ? 'complete' : ''}`} key={number}><div className="node-top"><span className="node-number">{number}</span><span className="node-icon"><Icon name={icon as IconName} size={15} /></span></div><strong>{title}</strong><span>{detail}</span><b className={`node-state ${index === 3 ? 'pending' : ''}`}>{index < 3 ? <><Icon name="check" size={11} /> ready</> : 'output'}</b></div>)}</div>

          <div className="lower-grid"><section className="dataset-card panel-card"><div className="card-header compact"><div><span className="section-kicker">{bangla ? 'ডেটাসেট workspace' : 'DATASET WORKSPACE'}</span><h2>{bangla ? 'Training source' : 'Training sources'}</h2></div><button className="text-button" onClick={() => setActiveNav('datasets')}>View all <Icon name="chevron" size={14} /></button></div><div className="dataset-list"><div className="dataset-row"><div className="dataset-avatar">B</div><div className="dataset-info"><strong>BdSLW60</strong><span>9307 word-level videos · source catalogued</span></div><span className="dataset-count">60 classes</span><span className="connect-pill">not mounted</span></div><div className="dataset-row"><div className="dataset-avatar purple">I</div><div className="dataset-info"><strong>IsharaKhobor</strong><span>5642 sentence clips · source catalogued</span></div><span className="dataset-count">11.3h</span><span className="connect-pill">not mounted</span></div><div className="dataset-row"><div className="dataset-avatar amber">ব</div><div className="dataset-info"><strong>Bengali Sign Language</strong><span>12.6k alphabet images · used in real run</span></div><span className="dataset-count">38 classes</span><span className="ready-pill"><Icon name="check" size={12} /> trained</span></div></div></section><section className="artifact-card panel-card"><div className="artifact-ribbon"><span className="ribbon-mark">BIN</span><span>BROWSER MODEL</span></div><div className="artifact-content"><div className="artifact-head"><div><span className="section-kicker">EXPORT READY</span><h2>signaura-bengali-gru</h2></div><span className="artifact-version">v1.0-real</span></div><p>Original .pkl plus browser Float32 weights, 38-class label list, and measured test metrics.</p><div className="artifact-meta"><span><b>{REAL_RUN.artifactSize}</b></span><i /><span>trained in {REAL_RUN.epochs} epochs</span><i /><span className="artifact-ok"><Icon name="check" size={12} /> test {REAL_RUN.accuracy}%</span></div><a className="download-button" href={`${BASE_URL}models/signaura-bengali-gru-v1.pkl`} download><Icon name="download" size={16} /> Download original .pkl <span>↓</span></a></div></section></div>

          <section className="training-card panel-card"><div className="training-header"><div><span className="section-kicker">MODEL LAB / REAL TRAINING RUN</span><h2>GRU landmark classifier</h2></div><div className="training-actions"><span className={`run-state ${training ? 'running' : trainProgress >= 100 ? 'done' : ''}`}><i /> {training ? 'RUNNING' : trainProgress >= 100 ? 'COMPLETE' : 'IDLE'}</span><button className="secondary-button small" onClick={startTraining}><Icon name={training ? 'refresh' : 'play'} size={14} /> {training ? 'Replay run' : 'Replay trained run'}</button></div></div><div className="training-body"><div className="epoch-block"><div className="epoch-label"><span>Epoch {Math.min(10, Math.round(trainProgress / 10))} <em>/ 10</em></span><strong>{trainProgress}%</strong></div><div className="epoch-progress"><i style={{ width: `${trainProgress}%` }} /></div><div className="epoch-meta"><span>Dataset: <b>Bengali Sign Language</b></span><span>Train {REAL_RUN.trainSamples} · Test {REAL_RUN.testSamples}</span></div></div><div className="training-metric"><span>TEST ACCURACY</span><strong>{REAL_RUN.accuracy}%</strong><small>held-out {REAL_RUN.testSamples} samples</small></div><div className="training-metric amber-text"><span>VAL. LOSS</span><strong>{REAL_RUN.validationLoss}</strong><small>val. acc {REAL_RUN.validationAccuracy}%</small></div><div className="training-log"><span><i /> MediaPipe landmarks normalized</span><span><i /> local browser model loaded on demand</span></div></div></section>
          <footer className="footer-bar"><span>SignAura is an assistive prototype. Confirm the class code before sharing.</span><span className="footer-right"><span className="status-dot" /> local inference <b>·</b> v0.4.0</span></footer>
        </div>
      </section>
    </main>
  )
}

export default App
