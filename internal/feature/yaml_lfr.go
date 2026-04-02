package feature

import (
	"fmt"
	"os"

	"gopkg.in/yaml.v3"
)

// ParaformerYAML 仅解析离线 Paraformer 目录下 config.yaml 中与特征相关的字段。
type ParaformerYAML struct {
	FrontendConf struct {
		Fs           int    `yaml:"fs"`
		NMels        int    `yaml:"n_mels"`
		FrameLength  int    `yaml:"frame_length"`
		FrameShift   int    `yaml:"frame_shift"`
		LFRM         int    `yaml:"lfr_m"`
		LFRN         int    `yaml:"lfr_n"`
		Window       string `yaml:"window"`
	} `yaml:"frontend_conf"`
}

// LoadParaformerFrontend 读取 config.yaml，返回采样率、LFR 与前端窗口配置。
func LoadParaformerFrontend(configPath string) (front ParaformerYAML, err error) {
	raw, err := os.ReadFile(configPath)
	if err != nil {
		return front, fmt.Errorf("read paraformer yaml %s: %w", configPath, err)
	}
	if err := yaml.Unmarshal(raw, &front); err != nil {
		return front, fmt.Errorf("yaml paraformer: %w", err)
	}
	if front.FrontendConf.LFRM <= 0 {
		front.FrontendConf.LFRM = 7
	}
	if front.FrontendConf.LFRN <= 0 {
		front.FrontendConf.LFRN = 6
	}
	return front, nil
}
