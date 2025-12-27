CXX = g++
CXXFLAGS = -std=c++17 -Wall -Wextra -I.
UTILSDIR = ultis

# Source files
UTILS_SOURCES = $(UTILSDIR)/ReadFile.cpp $(UTILSDIR)/MakeQuantParams.cpp
MUL_SOURCES = mul.cpp $(UTILS_SOURCES)
TEST_TARGET = test_mul

all: $(TEST_TARGET)

$(TEST_TARGET): test_mul.cpp $(MUL_SOURCES)
	$(CXX) $(CXXFLAGS) -o $@ $^

clean:
	rm -f $(TEST_TARGET)
	rm -rf ops_output

test: $(TEST_TARGET)
	./$(TEST_TARGET)

.PHONY: all clean test
