CC=g++
EX := pyramidaltiffwriter

CFLAGS+=`pkg-config --cflags openslide libtiff-4 glib-2.0`
LDFLAGS+=`pkg-config --libs openslide libtiff-4 glib-2.0`

OBJS=pyramidaltiffwriter.o

$(EX): $(OBJS)
	$(CC) -std=c++11 -o $(EX) $(OBJS) $(LDFLAGS)

%.o: %.cc
	$(CC) -std=c++11 $(CFLAGS) -o $@ -c $<

clean:
	rm -f $(EX) *.o
