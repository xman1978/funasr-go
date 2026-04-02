package pipeline

// AsrText 与对外 §6.1.3 一致。
type AsrText struct {
	SentenceID int    `json:"sentence_id"`
	StatusCode int    `json:"status_code"`
	BeginTime  int    `json:"begin_time"`
	EndTime    int    `json:"end_time"`
	Text       string `json:"text"`
	Timespan   int64  `json:"timespan"`
	VprName    string `json:"vprName,omitempty"`
}

// TaskPollEnvelope asrResult 单任务响应体（除顶层 message/result/status 外）。
type TaskPollEnvelope struct {
	Message string    `json:"message"`
	Data    []AsrText `json:"data"`
	Result  string    `json:"result"`
	Status  string    `json:"status"`
}

// TaskResultItem asrResults 元素。
type TaskResultItem struct {
	TaskID   string           `json:"taskId"`
	Response TaskPollEnvelope `json:"response"`
}
