package taifex

import "testing"

func TestParsePutCallRatio(t *testing.T) {
	rows, err := ParsePutCallRatio([]byte("date,p,c,r,po,co,ro\n2015/01/30,278957,262655,106.21,537451,481923,111.52,\n"))
	if err != nil {
		t.Fatal(err)
	}
	if len(rows) != 1 || rows[0]["date"] != "2015-01-30" || rows[0]["put_open_interest"] != 537451.0 || rows[0]["call_open_interest"] != 481923.0 {
		t.Fatalf("unexpected rows %v", rows)
	}
}

func TestParseRejectsWebPageAndBrokenRows(t *testing.T) {
	for _, body := range []string{"", "<!DOCTYPE HTML><html></html>", "a,b,c,d,e,f,g\n2015/01/30,x,1,1,1,1,1,\n", "a,b,c,d,e,f,g\n2015/01/30,1\n"} {
		if _, err := ParsePutCallRatio([]byte(body)); err == nil {
			t.Errorf("expected an error for %q", body)
		}
	}
}
