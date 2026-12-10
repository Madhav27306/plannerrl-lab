CMAKE ?= cmake
BUILD := cpp/build

.PHONY: cpp test-cpp eval-cpp

cpp:
	$(CMAKE) -S cpp -B $(BUILD) -DCMAKE_BUILD_TYPE=Release
	$(CMAKE) --build $(BUILD)

test-cpp: cpp
	ctest --test-dir $(BUILD) --output-on-failure

eval-cpp: cpp
	mkdir -p artifacts/cpp_eval
	$(BUILD)/plannerrl_eval \
		--scenarios data/curated/test.jsonl \
		--weights artifacts/baseline/weights.json \
		--reference artifacts/baseline/metrics.json \
		--split test \
		--out artifacts/cpp_eval/test_report.json \
		--repeats 100
