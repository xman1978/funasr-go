package vad

import "math"

// 离线 VAD 段切分：对照 FunASR runtime C++
//   runtime/onnxruntime/src/fsmn-vad.cpp  （ONNX 输出 [1,T,C]，逐帧 logit/prob）
//   runtime/onnxruntime/src/e2e-vad.h      （E2EVadModel + WindowDetector + GetFrameState）
//
// 与原先简化版 prob 状态机的差异要点：
//   - 帧级语音：exp(speech_prob) >= exp(noise_prob) + speech_noise_thres，其中 silence 由 sil_pdf_ids 求和后再 log（见 GetFrameState）
//   - 起止判决：200ms 滑窗 + sil_to_speech / speech_to_sil 的帧数门限（非简单“连续 N 帧”）
//   - 句尾静音：continuous sil→sil 且 (max_end_silence_time - speech_to_sil_time_thres) ms（非单用 speech_to_sil）
//   - 超长段：与 C++ 一致，用 max_single_segment_time / frame_in_ms

type e2eAudioChange int

const (
	e2eInvalid e2eAudioChange = iota
	e2eSpeech2Speech
	e2eSpeech2Sil
	e2eSil2Sil
	e2eSil2Speech
)

type e2eFrameState int

const (
	e2eFrmInvalid e2eFrameState = iota
	e2eFrmSil
	e2eFrmSpeech
)

type e2eVadState int

const (
	e2eStartNotDetected e2eVadState = iota
	e2eInSpeech
	e2eEndDetected
)

type e2eSegBuf struct {
	startMS, endMS int
	hasStart       bool
	hasEnd         bool
}

type windowDet struct {
	winSizeFrame     int
	winSum           int
	winState         []int
	curWinPos        int
	preState         e2eFrameState
	sil2SpeechThresh int
	speech2SilThresh int
}

func newWindowDet(windowSizeMs, silToSpeechMs, speechToSilMs, frameSizeMs int) *windowDet {
	wsz := windowSizeMs / frameSizeMs
	if wsz < 1 {
		wsz = 1
	}
	return &windowDet{
		winSizeFrame:     wsz,
		winState:         make([]int, wsz),
		preState:         e2eFrmSil,
		sil2SpeechThresh: max(1, silToSpeechMs/frameSizeMs),
		speech2SilThresh: max(1, speechToSilMs/frameSizeMs),
	}
}

func (w *windowDet) reset() {
	w.curWinPos = 0
	w.winSum = 0
	for i := range w.winState {
		w.winState[i] = 0
	}
	w.preState = e2eFrmSil
}

func (w *windowDet) detectOneFrame(fs e2eFrameState) e2eAudioChange {
	cur := 0
	switch fs {
	case e2eFrmSpeech:
		cur = 1
	case e2eFrmSil:
		cur = 0
	default:
		return e2eInvalid
	}
	w.winSum -= w.winState[w.curWinPos]
	w.winSum += cur
	w.winState[w.curWinPos] = cur
	w.curWinPos = (w.curWinPos + 1) % w.winSizeFrame

	if w.preState == e2eFrmSil && w.winSum >= w.sil2SpeechThresh {
		w.preState = e2eFrmSpeech
		return e2eSil2Speech
	}
	if w.preState == e2eFrmSpeech && w.winSum <= w.speech2SilThresh {
		w.preState = e2eFrmSil
		return e2eSpeech2Sil
	}
	if w.preState == e2eFrmSil {
		return e2eSil2Sil
	}
	return e2eSpeech2Speech
}

func (w *windowDet) latencyFrames(doExtend bool, lookbackMs, frameMs int) int {
	lat := w.winSizeFrame
	if doExtend {
		lat += lookbackMs / frameMs
	}
	return lat
}

type e2eOffline struct {
	y *YAMLRoot

	fim                    int
	maxEndSilMS            int
	maxSpeechFrames        int
	maxStartSilMS          int
	speechNoiseThres       float64
	speech2Noise           float64
	fePriorThres           float64
	detectMode             int
	doExtend               bool
	lookbackMS             int
	lookaheadMS            int
	silPDF                 []int
	windows                *windowDet
	vadState               e2eVadState
	continuousSilFrameCnt  int
	latestSpeechFrame      int
	lastSilFrame           int
	confirmedStart         int
	confirmedEnd           int
	numEndDetected         int
	outBuf                 []e2eSegBuf
	maxEndSilFrameCntThres int // ms，与 C++ max_end_sil_frame_cnt_thresh 一致
}

func newE2EOffline(y *YAMLRoot) *e2eOffline {
	m := y.ModelConf
	fim := m.FrameInMS
	if fim <= 0 {
		fim = 10
	}
	wsz := m.WindowSizeMS
	if wsz <= 0 {
		wsz = 200
	}
	silPDF := append([]int(nil), m.SilPDFIDs...)
	if len(silPDF) == 0 {
		silPDF = []int{0}
	}
	maxEndSilMS := m.MaxEndSilenceTime - m.SpeechToSilThres
	if maxEndSilMS < 1 {
		maxEndSilMS = 1
	}
	fePrior := m.FePriorThres
	if fePrior <= 0 {
		fePrior = 1e-4
	}
	s2n := m.Speech2NoiseRatio
	if s2n == 0 {
		s2n = 1.0
	}
	maxStart := m.MaxStartSilenceTime
	if maxStart <= 0 {
		maxStart = 3000
	}
	lb := m.LookbackMSP
	if lb <= 0 {
		lb = 200
	}
	la := m.LookaheadMSP
	if la <= 0 {
		la = 100
	}
	dm := 1
	if m.DetectMode != nil {
		dm = *m.DetectMode
	}
	return &e2eOffline{
		y:                      y,
		fim:                    fim,
		maxEndSilMS:            maxEndSilMS,
		maxSpeechFrames:        max(1, m.MaxSingleSegment/fim),
		maxStartSilMS:          maxStart,
		speechNoiseThres:       m.SpeechNoiseThres,
		speech2Noise:           s2n,
		fePriorThres:           fePrior,
		detectMode:             dm,
		doExtend:               m.DoExtend != 0,
		lookbackMS:             lb,
		lookaheadMS:            la,
		silPDF:                 silPDF,
		windows:                newWindowDet(wsz, m.SilToSpeechThres, m.SpeechToSilThres, fim),
		vadState:               e2eStartNotDetected,
		lastSilFrame:           -1,
		confirmedStart:         -1,
		confirmedEnd:           -1,
		maxEndSilFrameCntThres: maxEndSilMS,
	}
}

func softmax64(row []float32) []float64 {
	if len(row) == 0 {
		return nil
	}
	out := make([]float64, len(row))
	maxv := float64(row[0])
	for i := 1; i < len(row); i++ {
		f := float64(row[i])
		if f > maxv {
			maxv = f
		}
	}
	var sum float64
	for i, v := range row {
		out[i] = math.Exp(float64(v) - maxv)
		sum += out[i]
	}
	if sum <= 0 {
		return out
	}
	for i := range out {
		out[i] /= sum
	}
	return out
}

func (e *e2eOffline) getFrameState(scores []float32) e2eFrameState {
	// 无波形 dB：与官方默认 decibel_thres=-100、snr_thres=-100 时等效，仅走 NN 分支
	probs := softmax64(scores)
	var silSum float64
	for _, id := range e.silPDF {
		if id >= 0 && id < len(probs) {
			silSum += probs[id]
		}
	}
	if silSum > 1 {
		silSum = 1
	}
	if silSum < 1e-10 {
		silSum = 1e-10
	}
	spMass := 1.0 - silSum
	if spMass < 1e-10 {
		spMass = 1e-10
	}
	noiseProb := math.Log(silSum) * e.speech2Noise
	speechProb := math.Log(spMass)
	if math.Exp(speechProb) >= math.Exp(noiseProb)+e.speechNoiseThres {
		return e2eFrmSpeech
	}
	// C++ 在判 sil 时更新 noise_average_decibel；无 decibel 时跳过
	return e2eFrmSil
}

func (e *e2eOffline) applyFePrior(cur e2eFrameState) e2eFrameState {
	if cur == e2eFrmSpeech {
		if math.Abs(1.0) > e.fePriorThres {
			return e2eFrmSpeech
		}
		return e2eFrmSil
	}
	if cur == e2eFrmSil {
		return e2eFrmSil
	}
	return e2eFrmInvalid
}

func (e *e2eOffline) popDataToOutputBuf(startFrm, frmCnt int, firstStart, lastEnd bool) {
	if len(e.outBuf) == 0 || firstStart {
		e.outBuf = append(e.outBuf, e2eSegBuf{})
	}
	cur := &e.outBuf[len(e.outBuf)-1]
	if firstStart {
		cur.startMS = startFrm * e.fim
		cur.hasStart = true
	}
	cur.endMS = (startFrm + frmCnt) * e.fim
	if lastEnd {
		cur.hasEnd = true
	}
}

func (e *e2eOffline) onSilenceDetected(validFrame int) {
	e.lastSilFrame = validFrame
}

func (e *e2eOffline) onVoiceDetected(validFrame int) {
	e.latestSpeechFrame = validFrame
	e.popDataToOutputBuf(validFrame, 1, false, false)
}

func (e *e2eOffline) onVoiceStart(startFrame int, fakeResult bool) {
	if e.confirmedStart != -1 {
		return
	}
	e.confirmedStart = startFrame
	if !fakeResult && e.vadState == e2eStartNotDetected {
		e.popDataToOutputBuf(e.confirmedStart, 1, true, false)
	}
}

func (e *e2eOffline) onVoiceEnd(endFrame int, fakeResult, _ bool) {
	for t := e.latestSpeechFrame + 1; t < endFrame; t++ {
		e.onVoiceDetected(t)
	}
	if e.confirmedEnd != -1 {
		return
	}
	e.confirmedEnd = endFrame
	if !fakeResult {
		e.popDataToOutputBuf(e.confirmedEnd, 1, false, true)
	}
	e.numEndDetected++
}

func (e *e2eOffline) maybeOnVoiceEndIfLastFrame(isFinalFrame bool, curFrmIdx int) {
	if isFinalFrame {
		e.onVoiceEnd(curFrmIdx, false, true)
		e.vadState = e2eEndDetected
	}
}

func (e *e2eOffline) latencyFrmStart() int {
	return e.windows.latencyFrames(e.doExtend, e.lookbackMS, e.fim)
}

func (e *e2eOffline) detectOneFrame(curFrm e2eFrameState, curFrmIdx int, isFinalFrame bool) {
	if e.vadState == e2eEndDetected {
		return
	}
	tmp := e.applyFePrior(curFrm)
	chg := e.windows.detectOneFrame(tmp)
	frmShift := e.fim

	switch chg {
	case e2eSil2Speech:
		e.continuousSilFrameCnt = 0
		if e.vadState == e2eStartNotDetected {
			startFrm := max(0, curFrmIdx-e.latencyFrmStart())
			e.onVoiceStart(startFrm, false)
			e.vadState = e2eInSpeech
			for t := startFrm + 1; t <= curFrmIdx; t++ {
				e.onVoiceDetected(t)
			}
		} else if e.vadState == e2eInSpeech {
			for t := e.latestSpeechFrame + 1; t < curFrmIdx; t++ {
				e.onVoiceDetected(t)
			}
			if curFrmIdx-e.confirmedStart+1 > e.maxSpeechFrames {
				e.onVoiceEnd(curFrmIdx, false, false)
				e.vadState = e2eEndDetected
			} else if !isFinalFrame {
				e.onVoiceDetected(curFrmIdx)
			} else {
				e.maybeOnVoiceEndIfLastFrame(isFinalFrame, curFrmIdx)
			}
		}
	case e2eSpeech2Sil:
		e.continuousSilFrameCnt = 0
		if e.vadState == e2eStartNotDetected {
			// no-op
		} else if e.vadState == e2eInSpeech {
			if curFrmIdx-e.confirmedStart+1 > e.maxSpeechFrames {
				e.onVoiceEnd(curFrmIdx, false, false)
				e.vadState = e2eEndDetected
			} else if !isFinalFrame {
				e.onVoiceDetected(curFrmIdx)
			} else {
				e.maybeOnVoiceEndIfLastFrame(isFinalFrame, curFrmIdx)
			}
		}
	case e2eSpeech2Speech:
		e.continuousSilFrameCnt = 0
		if e.vadState == e2eInSpeech {
			if curFrmIdx-e.confirmedStart+1 > e.maxSpeechFrames {
				e.onVoiceEnd(curFrmIdx, false, false)
				e.vadState = e2eEndDetected
			} else if !isFinalFrame {
				e.onVoiceDetected(curFrmIdx)
			} else {
				e.maybeOnVoiceEndIfLastFrame(isFinalFrame, curFrmIdx)
			}
		}
	case e2eSil2Sil:
		e.continuousSilFrameCnt++
		if e.vadState == e2eStartNotDetected {
			if (e.detectMode == 0 && e.continuousSilFrameCnt*frmShift > e.maxStartSilMS) || (isFinalFrame && e.numEndDetected == 0) {
				for t := e.lastSilFrame + 1; t < curFrmIdx; t++ {
					e.onSilenceDetected(t)
				}
				e.onVoiceStart(0, true)
				e.onVoiceEnd(0, true, false)
				e.vadState = e2eEndDetected
			} else {
				if curFrmIdx >= e.latencyFrmStart() {
					e.onSilenceDetected(curFrmIdx - e.latencyFrmStart())
				}
			}
		} else if e.vadState == e2eInSpeech {
			if e.continuousSilFrameCnt*frmShift >= e.maxEndSilFrameCntThres {
				lookbackFrame := e.maxEndSilFrameCntThres / frmShift
				if e.doExtend {
					lookbackFrame -= e.lookaheadMS / frmShift
					lookbackFrame--
					if lookbackFrame < 0 {
						lookbackFrame = 0
					}
				}
				e.onVoiceEnd(curFrmIdx-lookbackFrame, false, false)
				e.vadState = e2eEndDetected
			} else if curFrmIdx-e.confirmedStart+1 > e.maxSpeechFrames {
				e.onVoiceEnd(curFrmIdx, false, false)
				e.vadState = e2eEndDetected
			} else if e.doExtend && !isFinalFrame {
				if e.continuousSilFrameCnt <= e.lookaheadMS/frmShift {
					e.onVoiceDetected(curFrmIdx)
				}
			} else {
				e.maybeOnVoiceEndIfLastFrame(isFinalFrame, curFrmIdx)
			}
		}
	}
	if e.vadState == e2eEndDetected && e.detectMode == 1 {
		e.resetDetection()
	}
}

func (e *e2eOffline) resetDetection() {
	e.continuousSilFrameCnt = 0
	e.latestSpeechFrame = 0
	e.lastSilFrame = -1
	e.confirmedStart = -1
	e.confirmedEnd = -1
	e.vadState = e2eStartNotDetected
	e.windows.reset()
}

func (e *e2eOffline) toSegments() []Segment {
	var out []Segment
	for _, b := range e.outBuf {
		if b.endMS > b.startMS {
			out = append(out, Segment{StartMS: b.startMS, EndMS: b.endMS})
		}
	}
	return out
}

// probsToSegmentsFunASR 对齐 FunASR C++ E2EVadModel 离线一路（单 chunk、is_final=true）。
func probsToSegmentsFunASR(probs [][]float32, y *YAMLRoot) []Segment {
	n := len(probs)
	if n == 0 {
		return nil
	}
	e := newE2EOffline(y)
	for i := n - 1; i >= 0; i-- {
		t := n - 1 - i
		fs := e.getFrameState(probs[t])
		isFinal := i == 0
		if !isFinal {
			e.detectOneFrame(fs, t, false)
		} else {
			e.detectOneFrame(fs, t, true)
		}
	}
	return e.toSegments()
}
