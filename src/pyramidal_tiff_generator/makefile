CC=g++
EX := pyramidaltiffwriter

CFLAGS+=`pkg-config --cflags openslide libtiff-4 glib-2.0`
LDFLAGS+=`pkg-config --libs openslide libtiff-4 glib-2.0`

BUILD_DIR=build

CPPVER=c++20

OBJS=pyramidaltiffwriter.o pyramidal_settings.o pyramidal_writer.o

$(EX): $(OBJS)
	$(CC) -std=$(CPPVER) -o $(BUILD_DIR)/$(EX) $(OBJS) $(LDFLAGS)

%.o: %.cc
	$(CC) -std=$(CPPVER) $(CFLAGS) -o $@ -c $<

clean:
	rm -f $(BUILD_DIR)/$(EX) *.o
