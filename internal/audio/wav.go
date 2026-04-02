package audio

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"io"
	"math"
)

// parseWAV 解析极简 RIFF WAV（fmt + data）；支持 PCM 16/32 与 float32。
func parseWAV(data []byte) ([]float32, *Info, error) {
	if len(data) < 12 {
		return nil, nil, ErrAudioDecodeFailed
	}
	if string(data[0:4]) != "RIFF" || string(data[8:12]) != "WAVE" {
		return nil, nil, ErrAudioDecodeFailed
	}
	r := bytes.NewReader(data[12:])
	var (
		audioFormat   uint16
		numChannels   uint16
		sampleRate    uint32
		bitsPerSample uint16
		dataBytes     []byte
	)
	for {
		var chunkID [4]byte
		var chunkSize int32
		if err := binary.Read(r, binary.LittleEndian, &chunkID); err != nil {
			break
		}
		if err := binary.Read(r, binary.LittleEndian, &chunkSize); err != nil {
			return nil, nil, ErrAudioDecodeFailed
		}
		payload := make([]byte, chunkSize)
		if _, err := io.ReadFull(r, payload); err != nil {
			return nil, nil, ErrAudioDecodeFailed
		}
		switch string(chunkID[:]) {
		case "fmt ":
			if len(payload) < 16 {
				return nil, nil, ErrAudioDecodeFailed
			}
			audioFormat = binary.LittleEndian.Uint16(payload[0:])
			numChannels = binary.LittleEndian.Uint16(payload[2:])
			sampleRate = binary.LittleEndian.Uint32(payload[4:])
			bitsPerSample = binary.LittleEndian.Uint16(payload[14:])
		case "data":
			dataBytes = payload
		}
	}
	if dataBytes == nil {
		return nil, nil, ErrAudioDecodeFailed
	}
	info := &Info{
		SampleRate:    int(sampleRate),
		Channels:      int(numChannels),
		BitsPerSample: int(bitsPerSample),
		Format:        "wav",
	}
	switch audioFormat {
	case 1:
		return pcmChunkToFloat(dataBytes, int(numChannels), int(bitsPerSample), info)
	case 3:
		if bitsPerSample != 32 {
			return nil, nil, fmt.Errorf("%w: float wav bits=%d", ErrAudioDecodeFailed, bitsPerSample)
		}
		n := len(dataBytes) / 4
		out := make([]float32, n)
		for i := 0; i < n; i++ {
			out[i] = math.Float32frombits(binary.LittleEndian.Uint32(dataBytes[i*4:]))
		}
		info.Samples = n / int(numChannels)
		return out, info, nil
	default:
		return nil, nil, ErrUnsupportedFormat
	}
}

func pcmChunkToFloat(b []byte, ch, bits int, info *Info) ([]float32, *Info, error) {
	switch bits {
	case 16:
		if len(b)%2 != 0 {
			return nil, nil, ErrAudioDecodeFailed
		}
		n := len(b) / 2
		out := make([]float32, n)
		for i := 0; i < n; i++ {
			v := int16(binary.LittleEndian.Uint16(b[i*2:]))
			out[i] = float32(v) / 32768.0
		}
		info.Samples = n / ch
		return out, info, nil
	case 32:
		if len(b)%4 != 0 {
			return nil, nil, ErrAudioDecodeFailed
		}
		n := len(b) / 4
		out := make([]float32, n)
		for i := 0; i < n; i++ {
			out[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[i*4:]))
		}
		info.Samples = n / ch
		return out, info, nil
	default:
		return nil, nil, ErrUnsupportedFormat
	}
}
