# Build the architecture figures in the project's LaTeX container.
DOCKER_IMAGE = oaklight/texlive:science-cn
DOCKER_RUN   = docker run --rm --user "$$(id -u):$$(id -g)" -e HOME=/tmp \
               -v "$(CURDIR)":/workspace -w /workspace $(DOCKER_IMAGE)

SRC = architecture.tex
PDF = architecture.pdf
FIVE_SRC = five-architectures.tex
FIVE_PDF = five-architectures.pdf

.PHONY: all build five clean clean-aux fmt

all: build

build: $(PDF)

five: $(FIVE_PDF)

$(FIVE_PDF): $(FIVE_SRC)
	$(DOCKER_RUN) pdflatex -interaction=nonstopmode -halt-on-error $(FIVE_SRC)
	$(DOCKER_RUN) pdflatex -interaction=nonstopmode -halt-on-error $(FIVE_SRC)

$(PDF): $(SRC)
	$(DOCKER_RUN) pdflatex -interaction=nonstopmode -halt-on-error $(SRC)
	$(DOCKER_RUN) pdflatex -interaction=nonstopmode -halt-on-error $(SRC)

clean:
	rm -f $(PDF) $(FIVE_PDF) *.aux *.log *.out

clean-aux:
	rm -f *.aux *.log *.out

fmt:
	$(DOCKER_RUN) latexindent -w -s $(SRC)
