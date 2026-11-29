CXX ?= g++
CXXFLAGS = -std=c++17 -O3 -march=native -mavx2 -mfma -fopenmp -Wall -Wextra -Werror

TARGET = ../bin/vulkann-codec

all: $(TARGET)

$(TARGET): vulkann_codec.cpp
	mkdir -p ../bin
	$(CXX) $(CXXFLAGS) vulkann_codec.cpp -o $(TARGET)

clean:
	rm -f $(TARGET)
